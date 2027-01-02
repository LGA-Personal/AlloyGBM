use alloygbm_core::{
    CategoricalStatePayloadV1, CoreError, MAX_MODEL_CLASSES, MAX_MODEL_FEATURES, MAX_MODEL_STUMPS,
    MODEL_FORMAT_V1, ModelArtifactSection, ModelMetadata, ModelSectionKind,
    checked_dense_element_count, decode_optional_categorical_state_section_v1,
    decode_optional_dart_tree_weights_section, decode_optional_linear_leaf_coefficients_section,
    decode_optional_native_categorical_splits_section, deserialize_model_artifact_v1,
    format_required_section_mode_error, required_section_compatibility_report,
};
use rayon::prelude::*;

mod quickscorer;
pub mod soft;
use quickscorer::{
    HybridQuickScorer, MIN_QUICKSCORER_ROWS, QuickScorerEnsemble, eval_dense_multiclass,
};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::sync::OnceLock;

const PARALLEL_PREDICT_MIN_ROWS: usize = 256;
const PARALLEL_PREDICT_MIN_WORK_ITEMS: usize = 16_384;
// Loading artifacts is a trust boundary: sparse heap-style node IDs can
// otherwise force large per-tree slot arrays before prediction ever runs. The
// same limit is enforced at train time (`encode_tree_node_id`), so every model
// the trainer emits loads and every artifact accepted here could have been
// trained.
use alloygbm_core::MAX_TREE_NODE_SLOTS;

fn checked_predictor_dense_element_count(
    row_count: usize,
    feature_count: usize,
) -> PredictorResult<usize> {
    checked_dense_element_count(row_count, feature_count)
        .map_err(|error| PredictorError::InvalidInput(error.to_string()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PredictorError {
    InvalidInput(String),
    ContractViolation(String),
    Core(CoreError),
}

impl Display for PredictorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::ContractViolation(msg) => write!(f, "contract violation: {msg}"),
            Self::Core(err) => write!(f, "core error: {err}"),
        }
    }
}

impl Error for PredictorError {}

impl From<CoreError> for PredictorError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

pub type PredictorResult<T> = Result<T, PredictorError>;

/// Return type for `decode_multiclass_trees_payload`:
/// `(num_classes, feature_count, baselines, per_class_stumps)`.
type MultiClassTreesPayload = (usize, usize, Vec<f32>, Vec<Vec<PredictorStump>>);

/// Compact linear leaf for fast predictor evaluation.
/// Stores regressor feature indices as `usize` for zero-cost indexing.
#[derive(Debug, Clone, PartialEq)]
struct LinearLeafCompact {
    intercept: f32,
    weights: Vec<f32>,
    feature_indices: Vec<usize>,
    feature_means: Vec<f32>,
    feature_inv_stds: Vec<f32>,
}

impl LinearLeafCompact {
    /// PL-leaf evaluation with v0.9.0 NaN policy: NaN feature values
    /// contribute 0.0 to the linear sum. Matches `LinearLeaf::eval` in
    /// `alloygbm_core`. See Limitation 4 in `docs/limitations.md`.
    #[inline]
    fn eval(&self, features: &[f32]) -> f32 {
        let mut v = self.intercept;
        for (slot, (w, &fi)) in self
            .weights
            .iter()
            .zip(self.feature_indices.iter())
            .enumerate()
        {
            if fi < features.len() {
                let x = features[fi];
                if x.is_finite() {
                    let mean = self.feature_means.get(slot).copied().unwrap_or(0.0);
                    let inv_std = self.feature_inv_stds.get(slot).copied().unwrap_or(1.0);
                    v += w * (x - mean) * inv_std;
                }
            }
        }
        v
    }

    fn scaled(&self, scale: f32) -> Self {
        Self {
            intercept: self.intercept * scale,
            weights: self.weights.iter().map(|w| w * scale).collect(),
            feature_indices: self.feature_indices.clone(),
            feature_means: self.feature_means.clone(),
            feature_inv_stds: self.feature_inv_stds.clone(),
        }
    }

    fn add_scalar(&mut self, value: f32) {
        self.intercept += value;
    }

    fn add_scaled_linear(&mut self, other: &Self, scale: f32) {
        self.intercept += other.intercept * scale;
        self.weights
            .extend(other.weights.iter().map(|weight| weight * scale));
        self.feature_indices
            .extend(other.feature_indices.iter().copied());
        self.feature_means
            .extend(other.feature_means.iter().copied());
        self.feature_inv_stds
            .extend(other.feature_inv_stds.iter().copied());
        self.merge_by_feature();
    }

    fn merge_by_feature(&mut self) {
        let n = self.feature_indices.len();
        if n <= 1 {
            return;
        }
        let mut grouped: BTreeMap<usize, Vec<(f32, f32, f32)>> = BTreeMap::new();
        let mut has_dup = false;
        for slot in 0..n {
            let fi = self.feature_indices[slot];
            let w = self.weights[slot];
            let mean = self.feature_means.get(slot).copied().unwrap_or(0.0);
            let inv_std = self.feature_inv_stds.get(slot).copied().unwrap_or(1.0);
            let entry = grouped.entry(fi).or_default();
            if !entry.is_empty() {
                has_dup = true;
            }
            entry.push((w, mean, inv_std));
        }
        if !has_dup {
            return;
        }

        let mut weights = Vec::with_capacity(grouped.len());
        let mut feature_indices = Vec::with_capacity(grouped.len());
        let mut feature_means = Vec::with_capacity(grouped.len());
        let mut feature_inv_stds = Vec::with_capacity(grouped.len());

        for (fi, terms) in grouped {
            if terms.len() == 1 {
                let (w, mean, inv_std) = terms[0];
                if w != 0.0 {
                    feature_indices.push(fi);
                    weights.push(w);
                    feature_means.push(mean);
                    feature_inv_stds.push(inv_std);
                }
                continue;
            }

            let (m0, s0) = (terms[0].1, terms[0].2);
            let same_stats = terms
                .iter()
                .all(|&(_, m, s)| m.to_bits() == m0.to_bits() && s.to_bits() == s0.to_bits());
            if same_stats {
                let sum_w: f64 = terms.iter().map(|&(w, _, _)| f64::from(w)).sum();
                let merged_w = sum_w as f32;
                if merged_w != 0.0 {
                    feature_indices.push(fi);
                    weights.push(merged_w);
                    feature_means.push(m0);
                    feature_inv_stds.push(s0);
                }
                continue;
            }

            // Rewrite sum_i w_i * (x - mean_i) * inv_std_i as slope * (x - offset/slope) * 1.0
            // so the term stays attached to `fi` and preserves the NaN/inf -> 0.0 policy.
            let mut slope = 0.0_f64;
            let mut offset = 0.0_f64;
            let mut max_abs_slope = 0.0_f64;
            for &(w, m, s) in &terms {
                let ws = f64::from(w) * f64::from(s);
                slope += ws;
                offset += ws * f64::from(m);
                max_abs_slope = max_abs_slope.max(ws.abs());
            }
            if slope == 0.0 && offset == 0.0 {
                continue;
            }

            let merged_w = slope as f32;
            let merged_mean = (offset / slope) as f32;
            if slope != 0.0
                && slope.abs() >= 1e-4 * max_abs_slope
                && merged_w.is_finite()
                && merged_mean.is_finite()
            {
                if merged_w != 0.0 {
                    feature_indices.push(fi);
                    weights.push(merged_w);
                    feature_means.push(merged_mean);
                    feature_inv_stds.push(1.0);
                }
            } else {
                // Near-exact slope cancellation: group only by identical (mean, inv_std)
                // to preserve precision and non-finite handling.
                let mut by_stats: Vec<(f64, f32, f32)> = Vec::new();
                for (w, m, s) in terms {
                    if let Some(existing) = by_stats.iter_mut().find(|(_, em, es)| {
                        em.to_bits() == m.to_bits() && es.to_bits() == s.to_bits()
                    }) {
                        existing.0 += f64::from(w);
                    } else {
                        by_stats.push((f64::from(w), m, s));
                    }
                }
                for (sum_w, m, s) in by_stats {
                    let w = sum_w as f32;
                    if w != 0.0 {
                        feature_indices.push(fi);
                        weights.push(w);
                        feature_means.push(m);
                        feature_inv_stds.push(s);
                    }
                }
            }
        }

        self.weights = weights;
        self.feature_indices = feature_indices;
        self.feature_means = feature_means;
        self.feature_inv_stds = feature_inv_stds;
    }
}

#[derive(Debug, Clone, PartialEq)]
struct PredictorStump {
    node_id: u32,
    feature_index: u32,
    threshold_bin: u16,
    default_left: bool,
    is_categorical: bool,
    categorical_bitset: Option<Vec<u8>>,
    gain: f32,
    left_leaf_value: f32,
    right_leaf_value: f32,
    left_linear: Option<LinearLeafCompact>,
    right_linear: Option<LinearLeafCompact>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PredictorLayoutPayload {
    feature_count: usize,
}

const NO_COMPACT_INDEX: u32 = u32::MAX;
const NODE_FLAG_DEFAULT_LEFT: u8 = 1 << 0;
const NODE_FLAG_CATEGORICAL: u8 = 1 << 1;

#[derive(Debug, Clone, Copy, PartialEq)]
struct CompactPredictorNode {
    feature_index: u32,
    threshold_bin: f32,
    left_child: u32,
    right_child: u32,
    left_leaf_value: f32,
    right_leaf_value: f32,
    categorical_index: u32,
    left_linear_index: u32,
    right_linear_index: u32,
    flags: u8,
}

#[derive(Debug, Clone, PartialEq)]
struct CompactPredictorTree {
    nodes: Vec<CompactPredictorNode>,
    categorical_bitsets: Vec<Vec<u8>>,
    linear_leaves: Vec<LinearLeafCompact>,
    root_index: u32,
    /// DART per-tree multiplicative weight before load-time contribution
    /// collapse. The final runtime value is always `1.0`.
    tree_weight: f32,
}

impl CompactPredictorNode {
    #[inline]
    fn default_left(self) -> bool {
        self.flags & NODE_FLAG_DEFAULT_LEFT != 0
    }

    #[inline]
    fn is_categorical(self) -> bool {
        self.flags & NODE_FLAG_CATEGORICAL != 0
    }

    #[inline]
    fn child_index(self, went_left: bool) -> u32 {
        if went_left {
            self.left_child
        } else {
            self.right_child
        }
    }
}

impl CompactPredictorTree {
    #[inline]
    fn linear_leaf(&self, index: u32) -> Option<&LinearLeafCompact> {
        (index != NO_COMPACT_INDEX).then(|| &self.linear_leaves[index as usize])
    }

    #[inline]
    fn eval_leaf(&self, node: CompactPredictorNode, went_left: bool, features: &[f32]) -> f32 {
        let (scalar, linear_index) = if went_left {
            (node.left_leaf_value, node.left_linear_index)
        } else {
            (node.right_leaf_value, node.right_linear_index)
        };
        self.linear_leaf(linear_index)
            .map_or(scalar, |leaf| leaf.eval(features))
    }
}

type PredictorTree = CompactPredictorTree;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PostTransformKind {
    Identity,
    Sigmoid,
    ExpClamped,
}

impl PostTransformKind {
    fn from_objective(objective: &str) -> Self {
        match objective {
            "binary_crossentropy" => Self::Sigmoid,
            "poisson" | "gamma" | "tweedie" => Self::ExpClamped,
            _ => Self::Identity,
        }
    }

    #[inline]
    fn apply(self, raw: f32) -> f32 {
        match self {
            Self::Identity => raw,
            Self::Sigmoid => sigmoid(raw),
            Self::ExpClamped => raw.clamp(-50.0, 50.0).exp(),
        }
    }
}

#[derive(Debug)]
pub struct Predictor {
    pub metadata: ModelMetadata,
    pub categorical_state: Option<CategoricalStatePayloadV1>,
    baseline_prediction: f32,
    trees: Vec<PredictorTree>,
    /// When true, `threshold_bin` fields contain float thresholds (not bin indices)
    /// and prediction uses `<` comparison instead of `<=`.
    use_float_thresholds: bool,
    // Multi-class fields (None for single-output models)
    num_classes: Option<usize>,
    baseline_predictions: Option<Vec<f32>>,
    class_trees: Option<Vec<Vec<PredictorTree>>>,
    /// Derived runtime caches populated lazily on the first batch of at least
    /// `MIN_QUICKSCORER_ROWS` rows; excluded from `PartialEq` because they
    /// contain `f32::NAN` sentinel thresholds.
    quickscorer: OnceLock<Option<HybridQuickScorer>>,
    class_quickscorers: OnceLock<Option<Vec<HybridQuickScorer>>>,
    post_transform: PostTransformKind,
    gain_importances: Vec<f64>,
}

impl Clone for Predictor {
    fn clone(&self) -> Self {
        Self {
            metadata: self.metadata.clone(),
            categorical_state: self.categorical_state.clone(),
            baseline_prediction: self.baseline_prediction,
            trees: self.trees.clone(),
            use_float_thresholds: self.use_float_thresholds,
            num_classes: self.num_classes,
            baseline_predictions: self.baseline_predictions.clone(),
            class_trees: self.class_trees.clone(),
            quickscorer: OnceLock::new(),
            class_quickscorers: OnceLock::new(),
            post_transform: self.post_transform,
            gain_importances: self.gain_importances.clone(),
        }
    }
}

impl PartialEq for Predictor {
    fn eq(&self, other: &Self) -> bool {
        self.metadata == other.metadata
            && self.categorical_state == other.categorical_state
            && self.baseline_prediction == other.baseline_prediction
            && self.trees == other.trees
            && self.use_float_thresholds == other.use_float_thresholds
            && self.num_classes == other.num_classes
            && self.baseline_predictions == other.baseline_predictions
            && self.class_trees == other.class_trees
            && self.post_transform == other.post_transform
    }
}

/// Route a categorical feature value against a node's category bitset.
/// Non-finite, negative, or out-of-range category IDs fall back to `default_left`.
#[inline]
pub(crate) fn categorical_goes_left(value: f32, bitset: &[u8], default_left: bool) -> bool {
    if !value.is_finite() || value < 0.0 || value > f32::from(u16::MAX) {
        return default_left;
    }
    let cat_id = value as usize;
    let byte_idx = cat_id / 8;
    let bit_idx = cat_id % 8;
    if byte_idx < bitset.len() {
        (bitset[byte_idx] & (1 << bit_idx)) != 0
    } else {
        default_left
    }
}

/// Determine if a prediction row goes left at a tree node.
/// Handles continuous (threshold comparison) and categorical (bitset membership) splits.
#[inline]
fn predictor_went_left(
    tree: &PredictorTree,
    node: CompactPredictorNode,
    feature_value: f32,
    use_float: bool,
) -> bool {
    if feature_value.is_nan() {
        node.default_left()
    } else if node.is_categorical() {
        (node.categorical_index != NO_COMPACT_INDEX)
            .then(|| &tree.categorical_bitsets[node.categorical_index as usize])
            .map_or(node.default_left(), |bs| {
                categorical_goes_left(feature_value, bs, node.default_left())
            })
    } else if use_float {
        feature_value < node.threshold_bin
    } else {
        feature_value <= node.threshold_bin
    }
}

#[inline]
fn predict_tree_contribution(tree: &PredictorTree, features: &[f32], use_float: bool) -> f32 {
    let mut node_index = tree.root_index;
    let mut terminal: Option<(CompactPredictorNode, bool)> = None;
    while let Some(node) = tree.nodes.get(node_index as usize).copied() {
        let feature_value = features[node.feature_index as usize];
        let went_left = predictor_went_left(tree, node, feature_value, use_float);
        terminal = Some((node, went_left));
        node_index = node.child_index(went_left);
    }

    match terminal {
        Some((node, went_left)) => tree.eval_leaf(node, went_left, features),
        None => 0.0,
    }
}

/// Walks one tree and returns the terminal leaf slot (`2 * node + went_right`)
/// together with the tree's contribution for the row. Empty trees return
/// `None` for the slot and a zero contribution.
#[inline]
fn predict_tree_leaf(
    tree: &PredictorTree,
    features: &[f32],
    use_float: bool,
) -> (Option<u32>, f32) {
    let mut node_index = tree.root_index;
    let mut terminal: Option<(u32, CompactPredictorNode, bool)> = None;
    while let Some(node) = tree.nodes.get(node_index as usize).copied() {
        let feature_value = features[node.feature_index as usize];
        let went_left = predictor_went_left(tree, node, feature_value, use_float);
        terminal = Some((node_index, node, went_left));
        node_index = node.child_index(went_left);
    }

    match terminal {
        Some((index, node, went_left)) => (
            Some(index * 2 + u32::from(!went_left)),
            tree.eval_leaf(node, went_left, features),
        ),
        None => (None, 0.0),
    }
}

/// Maps every leaf slot (`2 * node + went_right`) of a tree to a dense
/// ordinal `0..n_leaves`, numbered in compact-node order. Slots that lead to
/// a child node map to `NO_COMPACT_INDEX`.
fn tree_leaf_ordinals(tree: &PredictorTree) -> Vec<u32> {
    let mut ordinals = vec![NO_COMPACT_INDEX; tree.nodes.len() * 2];
    let mut next = 0_u32;
    for (index, node) in tree.nodes.iter().enumerate() {
        for (side, child) in [node.left_child, node.right_child].into_iter().enumerate() {
            if tree.nodes.get(child as usize).is_none() {
                ordinals[index * 2 + side] = next;
                next += 1;
            }
        }
    }
    ordinals
}

/// Per-row leaf membership for every tree of a single-output model.
///
/// Both vectors are row-major `row_count x tree_count`. Leaf indices are
/// dense per tree (`0..n_leaves`, like LightGBM's `pred_leaf`); `leaf_outputs`
/// holds each tree's contribution to the raw score, which for a linear leaf
/// varies with the row.
#[derive(Debug, Clone, PartialEq)]
pub struct LeafAssignments {
    pub tree_count: usize,
    pub leaf_indices: Vec<u32>,
    pub leaf_outputs: Vec<f32>,
}

/// Flattened node arrays for every tree, for tools that read the trees
/// directly (for example the leaf refit in the Python bindings).
///
/// Node arrays are concatenated across trees; `tree_offsets[t]..tree_offsets[t + 1]`
/// is tree `t`'s slice. Child indices are local to the tree; a child index
/// that is not a node of the tree means that side is a leaf, whose value is
/// `left_value` / `right_value` (the tree's full contribution for rows that
/// end there, DART weights already applied). Categorical bitsets are
/// concatenated the same way through `bitset_offsets` (one entry per node,
/// empty for numeric nodes).
#[derive(Debug, Clone, PartialEq)]
pub struct TreeArrays {
    pub use_float_thresholds: bool,
    /// 1 for single-output models, K for multiclass.
    pub output_count: usize,
    pub baselines: Vec<f32>,
    pub tree_offsets: Vec<u32>,
    pub tree_output: Vec<u32>,
    pub tree_root: Vec<u32>,
    pub feature_index: Vec<u32>,
    pub threshold: Vec<f32>,
    pub left_child: Vec<u32>,
    pub right_child: Vec<u32>,
    pub left_value: Vec<f32>,
    pub right_value: Vec<f32>,
    pub default_left: Vec<u8>,
    pub is_categorical: Vec<u8>,
    /// 1 when the node's left or right leaf is a linear leaf.
    pub has_linear_leaf: Vec<u8>,
    pub bitset_offsets: Vec<u32>,
    pub bitsets: Vec<u8>,
}

impl TreeArrays {
    fn push_tree(&mut self, tree: &PredictorTree, output: u32) {
        self.tree_output.push(output);
        self.tree_root.push(tree.root_index);
        for node in &tree.nodes {
            self.feature_index.push(node.feature_index);
            self.threshold.push(node.threshold_bin);
            self.left_child.push(node.left_child);
            self.right_child.push(node.right_child);
            self.left_value.push(node.left_leaf_value);
            self.right_value.push(node.right_leaf_value);
            self.default_left.push(u8::from(node.default_left()));
            self.is_categorical.push(u8::from(node.is_categorical()));
            self.has_linear_leaf.push(u8::from(
                node.left_linear_index != NO_COMPACT_INDEX
                    || node.right_linear_index != NO_COMPACT_INDEX,
            ));
            if node.is_categorical() && node.categorical_index != NO_COMPACT_INDEX {
                self.bitsets
                    .extend_from_slice(&tree.categorical_bitsets[node.categorical_index as usize]);
            }
            self.bitset_offsets.push(self.bitsets.len() as u32);
        }
        self.tree_offsets.push(self.feature_index.len() as u32);
    }
}

fn combine_branch_contribution(
    prefix_scalar: f32,
    prefix_linear: Option<&LinearLeafCompact>,
    branch_scalar: f32,
    branch_linear: Option<&LinearLeafCompact>,
    tree_weight: f32,
) -> (f32, Option<LinearLeafCompact>) {
    match (prefix_linear, branch_linear) {
        (None, None) => (prefix_scalar + tree_weight * branch_scalar, None),
        (Some(prefix), None) => {
            let mut combined = prefix.clone();
            combined.add_scalar(tree_weight * branch_scalar);
            (0.0, Some(combined))
        }
        (None, Some(branch)) => {
            let mut combined = branch.scaled(tree_weight);
            combined.add_scalar(prefix_scalar);
            (0.0, Some(combined))
        }
        (Some(prefix), Some(branch)) => {
            let mut combined = prefix.clone();
            combined.add_scaled_linear(branch, tree_weight);
            if prefix_scalar != 0.0 {
                combined.add_scalar(prefix_scalar);
            }
            (0.0, Some(combined))
        }
    }
}

fn store_collapsed_linear_leaf(
    tree: &mut PredictorTree,
    existing_index: u32,
    leaf: Option<LinearLeafCompact>,
) -> u32 {
    let Some(leaf) = leaf else {
        return NO_COMPACT_INDEX;
    };
    if existing_index != NO_COMPACT_INDEX {
        tree.linear_leaves[existing_index as usize] = leaf;
        existing_index
    } else {
        let index = tree.linear_leaves.len() as u32;
        tree.linear_leaves.push(leaf);
        index
    }
}

fn collapse_tree_branch_contributions(tree: &mut PredictorTree) {
    let tree_weight = tree.tree_weight;
    let mut stack = vec![(tree.root_index, 0.0_f32, None::<LinearLeafCompact>)];

    while let Some((node_index, prefix_scalar, prefix_linear)) = stack.pop() {
        let Some(node) = tree.nodes.get(node_index as usize).copied() else {
            continue;
        };

        let left_linear = tree.linear_leaf(node.left_linear_index).cloned();
        let right_linear = tree.linear_leaf(node.right_linear_index).cloned();

        let (collapsed_left_scalar, collapsed_left_linear) = combine_branch_contribution(
            prefix_scalar,
            prefix_linear.as_ref(),
            node.left_leaf_value,
            left_linear.as_ref(),
            tree_weight,
        );
        let (collapsed_right_scalar, collapsed_right_linear) = combine_branch_contribution(
            prefix_scalar,
            prefix_linear.as_ref(),
            node.right_leaf_value,
            right_linear.as_ref(),
            tree_weight,
        );

        let collapsed_left_index = store_collapsed_linear_leaf(
            tree,
            node.left_linear_index,
            collapsed_left_linear.clone(),
        );
        let collapsed_right_index = store_collapsed_linear_leaf(
            tree,
            node.right_linear_index,
            collapsed_right_linear.clone(),
        );
        let compact_node = &mut tree.nodes[node_index as usize];
        compact_node.left_leaf_value = collapsed_left_scalar;
        compact_node.left_linear_index = collapsed_left_index;
        compact_node.right_leaf_value = collapsed_right_scalar;
        compact_node.right_linear_index = collapsed_right_index;

        if node.left_child != NO_COMPACT_INDEX {
            stack.push((
                node.left_child,
                collapsed_left_scalar,
                collapsed_left_linear,
            ));
        }
        if node.right_child != NO_COMPACT_INDEX {
            stack.push((
                node.right_child,
                collapsed_right_scalar,
                collapsed_right_linear,
            ));
        }
    }

    tree.tree_weight = 1.0;
}

fn finalize_predictor_trees(
    trees: &mut [PredictorTree],
    feature_count: usize,
) -> PredictorResult<()> {
    for (tree_index, tree) in trees.iter().enumerate() {
        for (node_index, node) in tree.nodes.iter().enumerate() {
            if node.feature_index as usize >= feature_count {
                return Err(PredictorError::ContractViolation(format!(
                    "tree {tree_index} compact node {node_index} split feature_index {} exceeds model feature_count {}",
                    node.feature_index, feature_count
                )));
            }
        }
    }
    for tree in trees {
        collapse_tree_branch_contributions(tree);
    }
    Ok(())
}

fn build_class_quickscorers(
    class_trees: &[Vec<PredictorTree>],
    feature_count: usize,
    use_float_thresholds: bool,
) -> Option<Vec<HybridQuickScorer>> {
    class_trees
        .iter()
        .map(|trees| HybridQuickScorer::try_build(trees, feature_count, use_float_thresholds))
        .collect()
}

fn eval_hybrid_rows(
    hqs: &HybridQuickScorer,
    trees: &[PredictorTree],
    rows: &[Vec<f32>],
    baseline: f32,
    use_float: bool,
    post_transform: PostTransformKind,
) -> Vec<f32> {
    if hqs.fallback_tree_indices.is_empty() {
        return hqs.qs.eval_rows(rows, baseline, post_transform);
    }
    hqs.eval_mixed(
        rows.len(),
        |r| &rows[r],
        baseline,
        post_transform,
        |mut acc, range, row| {
            for tree in &trees[range] {
                acc += predict_tree_contribution(tree, row, use_float);
            }
            acc
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_hybrid_dense(
    hqs: &HybridQuickScorer,
    trees: &[PredictorTree],
    values: &[f32],
    row_count: usize,
    feature_count: usize,
    baseline: f32,
    use_float: bool,
    post_transform: PostTransformKind,
) -> Vec<f32> {
    if hqs.fallback_tree_indices.is_empty() {
        return hqs
            .qs
            .eval_dense(values, row_count, feature_count, baseline, post_transform);
    }
    hqs.eval_mixed(
        row_count,
        |r| &values[r * feature_count..(r + 1) * feature_count],
        baseline,
        post_transform,
        |mut acc, range, row| {
            for tree in &trees[range] {
                acc += predict_tree_contribution(tree, row, use_float);
            }
            acc
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_hybrid_dense_bytes(
    hqs: &HybridQuickScorer,
    trees: &[PredictorTree],
    bytes: &[u8],
    row_count: usize,
    feature_count: usize,
    baseline: f32,
    use_float: bool,
    post_transform: PostTransformKind,
) -> Vec<f32> {
    if hqs.fallback_tree_indices.is_empty() {
        return hqs
            .qs
            .eval_dense_bytes(bytes, row_count, feature_count, baseline, post_transform);
    }
    // Decode bounded batches for the tree walker as well as QuickScorer.
    let chunk_rows = (65_536 / feature_count).max(1);
    let mut output = Vec::with_capacity(row_count);
    let mut values = Vec::with_capacity(chunk_rows * feature_count);
    for chunk in bytes.chunks(chunk_rows * feature_count * size_of::<f32>()) {
        values.clear();
        values.extend(
            chunk
                .chunks_exact(size_of::<f32>())
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
        );
        output.extend(eval_hybrid_dense(
            hqs,
            trees,
            &values,
            values.len() / feature_count,
            feature_count,
            baseline,
            use_float,
            post_transform,
        ));
    }
    output
}

fn eval_hybrid_dense_multiclass(
    class_qs: &[HybridQuickScorer],
    class_trees: &[Vec<PredictorTree>],
    baselines: &[f32],
    values: &[f32],
    row_count: usize,
    feature_count: usize,
    use_float: bool,
) -> Vec<f32> {
    if class_qs.iter().all(|h| h.fallback_tree_indices.is_empty()) {
        let qs_refs: Vec<&QuickScorerEnsemble> = class_qs.iter().map(|h| &h.qs).collect();
        return eval_dense_multiclass(&qs_refs, baselines, values, row_count, feature_count);
    }

    let k = class_qs.len();
    let mut output = vec![0.0; row_count * k];
    for (class, hqs) in class_qs.iter().enumerate() {
        let logits = eval_hybrid_dense(
            hqs,
            &class_trees[class],
            values,
            row_count,
            feature_count,
            baselines[class],
            use_float,
            PostTransformKind::Identity,
        );
        for (row, logit) in output.chunks_exact_mut(k).zip(logits) {
            row[class] = logit;
        }
    }
    for row in output.chunks_exact_mut(k) {
        softmax_in_place(row);
    }
    output
}

impl Predictor {
    fn reset_quickscorers(&mut self) {
        self.quickscorer = OnceLock::new();
        self.class_quickscorers = OnceLock::new();
    }

    fn get_or_init_quickscorer(&self) -> Option<&HybridQuickScorer> {
        self.quickscorer
            .get_or_init(|| {
                if self.class_trees.is_some() {
                    return None;
                }
                HybridQuickScorer::try_build(
                    &self.trees,
                    self.metadata.feature_names.len(),
                    self.use_float_thresholds,
                )
            })
            .as_ref()
    }

    fn get_or_init_class_quickscorers(&self) -> Option<&[HybridQuickScorer]> {
        self.class_quickscorers
            .get_or_init(|| {
                let class_trees = self.class_trees.as_deref()?;
                build_class_quickscorers(
                    class_trees,
                    self.metadata.feature_names.len(),
                    self.use_float_thresholds,
                )
            })
            .as_deref()
    }

    pub fn new(metadata: ModelMetadata) -> Self {
        let post_transform = PostTransformKind::from_objective(&metadata.objective);
        let gain_importances = vec![0.0_f64; metadata.feature_names.len()];
        Self {
            metadata,
            categorical_state: None,
            baseline_prediction: 0.0,
            trees: Vec::new(),
            use_float_thresholds: false,
            num_classes: None,
            baseline_predictions: None,
            class_trees: None,
            quickscorer: OnceLock::new(),
            class_quickscorers: OnceLock::new(),
            post_transform,
            gain_importances,
        }
    }

    pub fn from_artifact_bytes(bytes: &[u8]) -> PredictorResult<Self> {
        let parsed = deserialize_model_artifact_v1(bytes).map_err(PredictorError::from)?;
        let metadata = parsed.contract.metadata;
        let metadata_feature_count = metadata.feature_names.len();
        let post_transform = PostTransformKind::from_objective(&metadata.objective);
        let categorical_state =
            decode_optional_categorical_state_section_v1(&parsed.sections, metadata_feature_count)
                .map_err(PredictorError::from)?;

        // Check for multi-class trees section first
        if let Some(mc_section) =
            optional_single_section(&parsed.sections, ModelSectionKind::MultiClassTrees)?
        {
            if metadata.objective != "multiclass_softmax" {
                return Err(PredictorError::ContractViolation(format!(
                    "MultiClassTrees requires objective multiclass_softmax, found {:?}",
                    metadata.objective
                )));
            }
            let predictor_layout =
                resolve_predictor_layout(&parsed.sections, metadata_feature_count)?;
            let (num_classes, feature_count, baselines, mut per_class_stumps) =
                decode_multiclass_trees_payload(&mc_section.payload)?;

            if metadata.num_classes != Some(num_classes as u32) {
                return Err(PredictorError::ContractViolation(format!(
                    "metadata num_classes {:?} does not match multiclass payload num_classes {num_classes}",
                    metadata.num_classes
                )));
            }
            if predictor_layout.feature_count != metadata_feature_count {
                return Err(PredictorError::ContractViolation(format!(
                    "predictor layout feature_count {} does not match metadata feature count {}",
                    predictor_layout.feature_count, metadata_feature_count
                )));
            }
            if feature_count != metadata_feature_count {
                return Err(PredictorError::ContractViolation(format!(
                    "multiclass trees feature_count {} does not match metadata feature count {}",
                    feature_count, metadata_feature_count
                )));
            }
            let total_stumps = per_class_stumps.iter().try_fold(0usize, |total, stumps| {
                total.checked_add(stumps.len()).ok_or_else(|| {
                    PredictorError::ContractViolation(
                        "multiclass flattened stump count overflow".to_string(),
                    )
                })
            })?;

            // Decode optional NativeCategoricalSplits section for multiclass.
            if let Some(cat_payload) =
                decode_optional_native_categorical_splits_section(&parsed.sections)
                    .map_err(PredictorError::from)?
            {
                for &feature_index in &cat_payload.native_categorical_feature_indices {
                    if feature_index as usize >= feature_count {
                        return Err(PredictorError::ContractViolation(format!(
                            "native categorical feature_index {feature_index} exceeds model feature_count {feature_count}"
                        )));
                    }
                }
                // Stump indices in the bitset section are global (flat) across all classes.
                let mut global_idx = 0usize;
                let stump_bitsets: std::collections::HashMap<u32, Vec<u8>> =
                    cat_payload.stump_bitsets.into_iter().collect();
                if let Some((&stump_index, _)) = stump_bitsets
                    .iter()
                    .find(|(stump_index, _)| **stump_index as usize >= total_stumps)
                {
                    return Err(PredictorError::ContractViolation(format!(
                        "native categorical stump index {stump_index} exceeds multiclass stump count {total_stumps}"
                    )));
                }
                for class_stumps in &mut per_class_stumps {
                    for stump in class_stumps.iter_mut() {
                        if let Some(bitset) = stump_bitsets.get(&(global_idx as u32)) {
                            if !stump.is_categorical {
                                return Err(PredictorError::ContractViolation(format!(
                                    "native categorical stump index {global_idx} targets a non-categorical split"
                                )));
                            }
                            stump.categorical_bitset = Some(bitset.clone());
                        }
                        global_idx += 1;
                    }
                }
            }

            // Decode optional linear leaf coefficients for multiclass.
            // Global stump index uses prefix-sum offsets:
            // global_idx = prefix[class_idx] + stump_within_class, where
            // prefix[k] = sum of stump counts for classes 0..k.
            if let Some(ll_payload) =
                decode_optional_linear_leaf_coefficients_section(&parsed.sections)
                    .map_err(PredictorError::from)?
            {
                // Build prefix sums from per-class stump counts.
                let mut prefix = vec![0usize; per_class_stumps.len() + 1];
                for (k, cs) in per_class_stumps.iter().enumerate() {
                    prefix[k + 1] = prefix[k] + cs.len();
                }
                for entry in ll_payload.entries {
                    let global_idx = entry.stump_idx as usize;
                    if global_idx >= total_stumps {
                        return Err(PredictorError::ContractViolation(format!(
                            "linear leaf stump index {} exceeds multiclass stump count {total_stumps}",
                            entry.stump_idx
                        )));
                    }
                    // Binary search to find which class this index belongs to.
                    // partition_point on prefix[1..] finds first k where prefix[k+1] > global_idx.
                    let class_idx = prefix[1..].partition_point(|&p| p <= global_idx);
                    let stump_idx = global_idx - prefix[class_idx];
                    if let Some(ll) = entry.left_leaf {
                        validate_linear_leaf_features(&ll, feature_count, entry.stump_idx)?;
                        per_class_stumps[class_idx][stump_idx].left_linear =
                            Some(linear_leaf_to_compact(&ll));
                    }
                    if let Some(rl) = entry.right_leaf {
                        validate_linear_leaf_features(&rl, feature_count, entry.stump_idx)?;
                        per_class_stumps[class_idx][stump_idx].right_linear =
                            Some(linear_leaf_to_compact(&rl));
                    }
                }
            }

            let dart_weights = decode_optional_dart_tree_weights_section(&parsed.sections)
                .map_err(PredictorError::from)?
                .map(|payload| payload.weights);
            if let Some(weights) = dart_weights.as_ref()
                && weights.len() != total_stumps
            {
                return Err(PredictorError::ContractViolation(format!(
                    "multiclass DartTreeWeights length {} != flattened stump count {total_stumps}",
                    weights.len(),
                )));
            }

            let mut class_trees = Vec::with_capacity(num_classes);
            let mut class_offset = 0_usize;
            for stumps in &per_class_stumps {
                let (mut trees, tree_ids) = build_predictor_trees(stumps)?;
                if let Some(weights) = dart_weights.as_ref() {
                    let class_end = class_offset + stumps.len();
                    apply_dart_tree_weights(
                        &mut trees,
                        &tree_ids,
                        stumps,
                        &weights[class_offset..class_end],
                    )?;
                    class_offset = class_end;
                }
                finalize_predictor_trees(&mut trees, metadata_feature_count)?;
                class_trees.push(trees);
            }

            let mut gain_importances = vec![0.0_f64; metadata_feature_count];
            for stumps in &per_class_stumps {
                for stump in stumps {
                    if let Some(slot) = gain_importances.get_mut(stump.feature_index as usize)
                        && stump.gain > 0.0
                    {
                        *slot += f64::from(stump.gain);
                    }
                }
            }

            return Ok(Self {
                metadata,
                categorical_state,
                baseline_prediction: 0.0,
                trees: Vec::new(),
                use_float_thresholds: false,
                num_classes: Some(num_classes),
                baseline_predictions: Some(baselines),
                class_trees: Some(class_trees),
                quickscorer: OnceLock::new(),
                class_quickscorers: OnceLock::new(),
                post_transform,
                gain_importances,
            });
        }

        // Single-output path (existing behavior)
        if metadata.objective == "multiclass_softmax" || metadata.num_classes.is_some() {
            return Err(PredictorError::ContractViolation(
                "multiclass metadata requires a MultiClassTrees artifact".to_string(),
            ));
        }
        let compatibility_report = required_section_compatibility_report(&parsed.sections);
        if !compatibility_report.legacy_compatible {
            return Err(PredictorError::ContractViolation(
                format_required_section_mode_error(compatibility_report, true),
            ));
        }
        let trees_section = required_single_section(&parsed.sections, ModelSectionKind::Trees)?;
        let predictor_layout = resolve_predictor_layout(&parsed.sections, metadata_feature_count)?;
        let (payload_feature_count, baseline_prediction, mut stumps) =
            decode_trained_model_payload(&trees_section.payload)?;

        // Decode optional NativeCategoricalSplits section and populate stump bitsets.
        if let Some(cat_payload) =
            decode_optional_native_categorical_splits_section(&parsed.sections)
                .map_err(PredictorError::from)?
        {
            for &feature_index in &cat_payload.native_categorical_feature_indices {
                if feature_index as usize >= payload_feature_count {
                    return Err(PredictorError::ContractViolation(format!(
                        "native categorical feature_index {feature_index} exceeds model feature_count {payload_feature_count}"
                    )));
                }
            }
            for (stump_index, bitset) in cat_payload.stump_bitsets {
                let idx = stump_index as usize;
                let stump_count = stumps.len();
                let stump = stumps.get_mut(idx).ok_or_else(|| {
                    PredictorError::ContractViolation(format!(
                        "native categorical stump index {stump_index} exceeds stump count {stump_count}"
                    ))
                })?;
                if !stump.is_categorical {
                    return Err(PredictorError::ContractViolation(format!(
                        "native categorical stump index {stump_index} targets a non-categorical split"
                    )));
                }
                stump.categorical_bitset = Some(bitset);
            }
        }

        // Decode optional linear leaf coefficients for single-output.
        if let Some(ll_payload) = decode_optional_linear_leaf_coefficients_section(&parsed.sections)
            .map_err(PredictorError::from)?
        {
            for entry in ll_payload.entries {
                let idx = entry.stump_idx as usize;
                if idx >= stumps.len() {
                    return Err(PredictorError::ContractViolation(format!(
                        "linear leaf stump index {} exceeds stump count {}",
                        entry.stump_idx,
                        stumps.len()
                    )));
                }
                if let Some(ll) = entry.left_leaf {
                    validate_linear_leaf_features(&ll, payload_feature_count, entry.stump_idx)?;
                    stumps[idx].left_linear = Some(linear_leaf_to_compact(&ll));
                }
                if let Some(rl) = entry.right_leaf {
                    validate_linear_leaf_features(&rl, payload_feature_count, entry.stump_idx)?;
                    stumps[idx].right_linear = Some(linear_leaf_to_compact(&rl));
                }
            }
        }

        if predictor_layout.feature_count != metadata_feature_count {
            return Err(PredictorError::ContractViolation(format!(
                "predictor layout feature_count {} does not match metadata feature count {}",
                predictor_layout.feature_count, metadata_feature_count
            )));
        }
        if payload_feature_count != predictor_layout.feature_count {
            return Err(PredictorError::ContractViolation(format!(
                "trees payload feature_count {} does not match predictor layout feature_count {}",
                payload_feature_count, predictor_layout.feature_count
            )));
        }
        if payload_feature_count != metadata_feature_count {
            return Err(PredictorError::ContractViolation(format!(
                "trees payload feature_count {} does not match metadata feature count {}",
                payload_feature_count, metadata_feature_count
            )));
        }

        let (mut trees, tree_ids) = build_predictor_trees(&stumps)?;

        // Decode optional DartTreeWeights and apply per-tree weights.
        if let Some(dart_payload) = decode_optional_dart_tree_weights_section(&parsed.sections)
            .map_err(PredictorError::from)?
        {
            apply_dart_tree_weights(&mut trees, &tree_ids, &stumps, &dart_payload.weights)?;
        }
        finalize_predictor_trees(&mut trees, metadata_feature_count)?;

        let mut gain_importances = vec![0.0_f64; metadata_feature_count];
        for stump in &stumps {
            if let Some(slot) = gain_importances.get_mut(stump.feature_index as usize)
                && stump.gain > 0.0
            {
                *slot += f64::from(stump.gain);
            }
        }

        Ok(Self {
            metadata,
            categorical_state,
            baseline_prediction,
            trees,
            use_float_thresholds: false,
            num_classes: None,
            baseline_predictions: None,
            class_trees: None,
            quickscorer: OnceLock::new(),
            class_quickscorers: OnceLock::new(),
            post_transform,
            gain_importances,
        })
    }

    /// Convert bin-index thresholds to float thresholds using per-feature min/max.
    /// After calling this, prediction compares raw float features directly — no quantization needed.
    /// Uses the midpoint between adjacent bin boundaries as the float threshold, with `<` comparison.
    ///
    /// `max_data_bin` is the maximum bin index used for data (excluding the NaN sentinel).
    /// For the default 256-bin configuration this is 254; for wider bins (e.g. 512) it is
    /// `max_bins - 2`.
    pub fn convert_bin_thresholds_to_float(
        &mut self,
        feature_mins: &[f32],
        feature_maxs: &[f32],
        max_data_bin: u16,
    ) -> PredictorResult<()> {
        if self.use_float_thresholds {
            return Err(PredictorError::ContractViolation(
                "bin thresholds have already been converted to float".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        if feature_mins.len() != feature_count || feature_maxs.len() != feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_mins/maxs length ({}/{}) must match feature_count {}",
                feature_mins.len(),
                feature_maxs.len(),
                feature_count
            )));
        }
        let divisor = max_data_bin as f32;
        let convert = |node: &mut CompactPredictorNode, fi: usize| {
            let min_val = feature_mins[fi];
            let max_val = feature_maxs[fi];
            let span = max_val - min_val;
            if span <= f32::EPSILON {
                node.threshold_bin = min_val + f32::EPSILON;
            } else {
                let bin = node.threshold_bin;
                node.threshold_bin = min_val + ((bin + 0.5) / divisor) * span;
            }
        };
        for tree in &mut self.trees {
            for node in &mut tree.nodes {
                let fi = node.feature_index as usize;
                convert(node, fi);
            }
        }
        if let Some(class_trees) = &mut self.class_trees {
            for trees in class_trees.iter_mut() {
                for tree in trees.iter_mut() {
                    for node in &mut tree.nodes {
                        let fi = node.feature_index as usize;
                        convert(node, fi);
                    }
                }
            }
        }
        self.use_float_thresholds = true;
        self.reset_quickscorers();
        Ok(())
    }

    /// Convert bin-index thresholds to float thresholds using per-feature quantile cuts.
    /// For quantile binning: `bin = bisect_right(cuts, value)`, split is `bin <= threshold_bin`.
    /// The float equivalent: `value < cuts[threshold_bin]`.
    pub fn convert_bin_thresholds_to_float_quantile(
        &mut self,
        feature_cuts: &[Vec<f32>],
    ) -> PredictorResult<()> {
        if self.use_float_thresholds {
            return Err(PredictorError::ContractViolation(
                "bin thresholds have already been converted to float".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        if feature_cuts.len() != feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_cuts length {} must match feature_count {}",
                feature_cuts.len(),
                feature_count
            )));
        }
        let convert = |node: &mut CompactPredictorNode, fi: usize| {
            let cuts = &feature_cuts[fi];
            let bin = node.threshold_bin as usize;
            node.threshold_bin = if bin < cuts.len() {
                cuts[bin]
            } else {
                f32::MAX
            };
        };
        for tree in &mut self.trees {
            for node in &mut tree.nodes {
                let fi = node.feature_index as usize;
                convert(node, fi);
            }
        }
        if let Some(class_trees) = &mut self.class_trees {
            for trees in class_trees.iter_mut() {
                for tree in trees.iter_mut() {
                    for node in &mut tree.nodes {
                        let fi = node.feature_index as usize;
                        convert(node, fi);
                    }
                }
            }
        }
        self.use_float_thresholds = true;
        self.reset_quickscorers();
        Ok(())
    }

    /// Convert bin-index thresholds to float thresholds for pre-binned integer data.
    /// For pre-binned data, values are integers (0..max_bin) and split is `bin <= threshold_bin`.
    /// The float equivalent: `value < threshold_bin + 0.5`.
    pub fn convert_bin_thresholds_to_float_prebinned(&mut self) -> PredictorResult<()> {
        if self.use_float_thresholds {
            return Err(PredictorError::ContractViolation(
                "bin thresholds have already been converted to float".to_string(),
            ));
        }
        for tree in &mut self.trees {
            for node in &mut tree.nodes {
                node.threshold_bin += 0.5;
            }
        }
        if let Some(class_trees) = &mut self.class_trees {
            for trees in class_trees.iter_mut() {
                for tree in trees.iter_mut() {
                    for node in &mut tree.nodes {
                        node.threshold_bin += 0.5;
                    }
                }
            }
        }
        self.use_float_thresholds = true;
        self.reset_quickscorers();
        Ok(())
    }

    pub fn is_multiclass(&self) -> bool {
        self.num_classes.is_some()
    }

    pub fn num_classes(&self) -> Option<usize> {
        self.num_classes
    }

    pub fn feature_count(&self) -> usize {
        self.metadata.feature_names.len()
    }

    pub fn predict_row(&self, features: &[f32]) -> PredictorResult<f32> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use predict_batch_multiclass for multi-class models".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        if features.len() != feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature length {} does not match model feature_count {}",
                features.len(),
                feature_count
            )));
        }
        let raw = self.predict_row_with_feature_count(features, feature_count)?;
        Ok(self.post_transform(raw))
    }

    fn predict_row_with_feature_count(
        &self,
        features: &[f32],
        _feature_count: usize,
    ) -> PredictorResult<f32> {
        let use_float = self.use_float_thresholds;
        let mut prediction = self.baseline_prediction;
        for tree in &self.trees {
            prediction += predict_tree_contribution(tree, features, use_float);
        }

        Ok(prediction)
    }

    pub fn predict_batch(&self, rows: &[Vec<f32>]) -> PredictorResult<Vec<f32>> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use predict_batch_multiclass for multi-class models".to_string(),
            ));
        }
        if rows.is_empty() {
            return Err(PredictorError::InvalidInput(
                "rows cannot be empty".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        for row in rows {
            if row.len() != feature_count {
                return Err(PredictorError::InvalidInput(format!(
                    "feature length {} does not match model feature_count {}",
                    row.len(),
                    feature_count
                )));
            }
        }

        if rows.len() >= MIN_QUICKSCORER_ROWS
            && let Some(hqs) = self.get_or_init_quickscorer()
        {
            return Ok(eval_hybrid_rows(
                hqs,
                &self.trees,
                rows,
                self.baseline_prediction,
                self.use_float_thresholds,
                self.post_transform,
            ));
        }

        if should_parallel_predict_batch(rows.len(), self.trees.len()) {
            rows.par_iter()
                .map(|row| {
                    let raw = self.predict_row_with_feature_count(row, feature_count)?;
                    Ok(self.post_transform(raw))
                })
                .collect()
        } else {
            rows.iter()
                .map(|row| {
                    let raw = self.predict_row_with_feature_count(row, feature_count)?;
                    Ok(self.post_transform(raw))
                })
                .collect()
        }
    }

    /// Predict from a flat row-major dense slice — zero per-row allocation.
    pub fn predict_batch_dense(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
    ) -> PredictorResult<Vec<f32>> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use predict_batch_dense_multiclass for multi-class models".to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        if values.len() != expected_elements {
            return Err(PredictorError::InvalidInput(format!(
                "values length {} does not match row_count * feature_count {}",
                values.len(),
                expected_elements
            )));
        }

        if row_count >= MIN_QUICKSCORER_ROWS
            && let Some(hqs) = self.get_or_init_quickscorer()
        {
            return Ok(eval_hybrid_dense(
                hqs,
                &self.trees,
                values,
                row_count,
                feature_count,
                self.baseline_prediction,
                self.use_float_thresholds,
                self.post_transform,
            ));
        }

        if should_parallel_predict_batch(row_count, self.trees.len()) {
            (0..row_count)
                .into_par_iter()
                .map(|row_index| {
                    let row = &values[row_index * feature_count..(row_index + 1) * feature_count];
                    let raw = self.predict_row_dense_unchecked(row, feature_count)?;
                    Ok(self.post_transform(raw))
                })
                .collect()
        } else {
            (0..row_count)
                .map(|row_index| {
                    let row = &values[row_index * feature_count..(row_index + 1) * feature_count];
                    let raw = self.predict_row_dense_unchecked(row, feature_count)?;
                    Ok(self.post_transform(raw))
                })
                .collect()
        }
    }

    /// Raw per-feature split-gain sums accumulated across all splits in the model.
    pub fn gain_feature_importances(&self) -> &[f64] {
        &self.gain_importances
    }

    /// Predict from a flat row-major dense slice with optional `num_iteration`
    /// truncation (evaluating only the first `num_iteration` trees) and optional
    /// raw-margin output (skipping post-transform such as sigmoid/exp).
    pub fn predict_batch_dense_with_options(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PredictorResult<Vec<f32>> {
        if !raw && num_iteration.is_none() {
            return self.predict_batch_dense(values, row_count, feature_count);
        }
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use predict_batch_dense_multiclass_with_options for multi-class models"
                    .to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        if values.len() != expected_elements {
            return Err(PredictorError::InvalidInput(format!(
                "values length {} does not match row_count * feature_count {}",
                values.len(),
                expected_elements
            )));
        }
        let limit = num_iteration.map_or(self.trees.len(), |n| n.min(self.trees.len()));
        let trees = &self.trees[..limit];
        let use_float = self.use_float_thresholds;
        let eval_row = |row: &[f32]| -> f32 {
            let mut sum = self.baseline_prediction;
            for tree in trees {
                sum += predict_tree_contribution(tree, row, use_float);
            }
            if raw { sum } else { self.post_transform(sum) }
        };
        if should_parallel_predict_batch(row_count, limit) {
            Ok((0..row_count)
                .into_par_iter()
                .map(|row_index| {
                    eval_row(&values[row_index * feature_count..(row_index + 1) * feature_count])
                })
                .collect())
        } else {
            Ok((0..row_count)
                .map(|row_index| {
                    eval_row(&values[row_index * feature_count..(row_index + 1) * feature_count])
                })
                .collect())
        }
    }

    /// Inner prediction on a row slice — no length validation (caller ensures correctness).
    fn predict_row_dense_unchecked(
        &self,
        features: &[f32],
        _feature_count: usize,
    ) -> PredictorResult<f32> {
        let use_float = self.use_float_thresholds;
        let mut prediction = self.baseline_prediction;
        for tree in &self.trees {
            prediction += predict_tree_contribution(tree, features, use_float);
        }
        Ok(prediction)
    }

    /// Predict from raw native-endian f32 bytes — avoids Python list→Vec<f32> overhead.
    /// Each parallel chunk converts bytes→f32 and predicts on the fly using a thread-local
    /// row buffer, avoiding any large intermediate allocation.
    pub fn predict_batch_dense_bytes(
        &self,
        bytes: &[u8],
        row_count: usize,
        feature_count: usize,
    ) -> PredictorResult<Vec<f32>> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use predict_batch_multiclass for multi-class models".to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        let expected_bytes = expected_elements.checked_mul(std::mem::size_of::<f32>()).ok_or_else(
            || {
                PredictorError::InvalidInput(format!(
                    "row_count * feature_count * 4 overflows usize ({row_count} * {feature_count} * 4)"
                ))
            },
        )?;
        if bytes.len() != expected_bytes {
            return Err(PredictorError::InvalidInput(format!(
                "bytes length {} does not match expected {} (row_count={} * feature_count={} * 4)",
                bytes.len(),
                expected_bytes,
                row_count,
                feature_count
            )));
        }
        if row_count >= MIN_QUICKSCORER_ROWS
            && let Some(hqs) = self.get_or_init_quickscorer()
        {
            return Ok(eval_hybrid_dense_bytes(
                hqs,
                &self.trees,
                bytes,
                row_count,
                feature_count,
                self.baseline_prediction,
                self.use_float_thresholds,
                self.post_transform,
            ));
        }
        let row_bytes = feature_count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                PredictorError::InvalidInput("feature_count * 4 overflows usize".to_string())
            })?;
        let chunk_size = 4096.max(row_count / (rayon::current_num_threads().max(1) * 4));
        let mut predictions = vec![0.0_f32; row_count];

        // Each parallel chunk gets one reusable row buffer (feature_count × 4 bytes).
        predictions
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_size;
                let mut row_buf = vec![0.0_f32; feature_count];
                for (local_idx, pred) in out_chunk.iter_mut().enumerate() {
                    let row_index = row_start + local_idx;
                    let byte_start = row_index * row_bytes;
                    for (fi, item) in row_buf.iter_mut().enumerate().take(feature_count) {
                        let bi = byte_start + fi * 4;
                        *item = f32::from_ne_bytes([
                            bytes[bi],
                            bytes[bi + 1],
                            bytes[bi + 2],
                            bytes[bi + 3],
                        ]);
                    }
                    let raw = self.predict_row_dense_unchecked(&row_buf, feature_count)?;
                    *pred = self.post_transform(raw);
                }
                Ok::<(), PredictorError>(())
            })?;

        Ok(predictions)
    }

    /// Leaf index and per-tree contribution for every row and tree, from a
    /// flat row-major dense slice. Single-output models only.
    pub fn predict_leaf_dense(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
    ) -> PredictorResult<LeafAssignments> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "leaf indices are only available for single-output models".to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        if values.len() != expected_elements {
            return Err(PredictorError::InvalidInput(format!(
                "values length {} does not match row_count * feature_count {}",
                values.len(),
                expected_elements
            )));
        }
        let tree_count = self.trees.len();
        let output_count = row_count.checked_mul(tree_count).ok_or_else(|| {
            PredictorError::InvalidInput(format!(
                "row_count * tree_count overflows usize ({row_count} * {tree_count})"
            ))
        })?;
        let ordinals: Vec<Vec<u32>> = self.trees.iter().map(tree_leaf_ordinals).collect();
        let use_float = self.use_float_thresholds;
        let mut leaf_indices = vec![0_u32; output_count];
        let mut leaf_outputs = vec![0.0_f32; output_count];
        if tree_count == 0 {
            return Ok(LeafAssignments {
                tree_count,
                leaf_indices,
                leaf_outputs,
            });
        }

        let fill_row = |row_index: usize, indices: &mut [u32], outputs: &mut [f32]| {
            let row = &values[row_index * feature_count..(row_index + 1) * feature_count];
            for (tree_index, tree) in self.trees.iter().enumerate() {
                let (slot, output) = predict_tree_leaf(tree, row, use_float);
                indices[tree_index] = slot.map_or(0, |slot| ordinals[tree_index][slot as usize]);
                outputs[tree_index] = output;
            }
        };
        if should_parallel_predict_batch(row_count, tree_count) {
            leaf_indices
                .par_chunks_mut(tree_count)
                .zip(leaf_outputs.par_chunks_mut(tree_count))
                .enumerate()
                .for_each(|(row_index, (indices, outputs))| fill_row(row_index, indices, outputs));
        } else {
            leaf_indices
                .chunks_mut(tree_count)
                .zip(leaf_outputs.chunks_mut(tree_count))
                .enumerate()
                .for_each(|(row_index, (indices, outputs))| fill_row(row_index, indices, outputs));
        }
        Ok(LeafAssignments {
            tree_count,
            leaf_indices,
            leaf_outputs,
        })
    }

    /// Every tree's nodes as flat arrays. Multiclass models list each class's
    /// trees in turn, tagged by `tree_output`.
    pub fn tree_arrays(&self) -> TreeArrays {
        let mut arrays = TreeArrays {
            use_float_thresholds: self.use_float_thresholds,
            output_count: 1,
            baselines: vec![self.baseline_prediction],
            tree_offsets: vec![0],
            tree_output: Vec::new(),
            tree_root: Vec::new(),
            feature_index: Vec::new(),
            threshold: Vec::new(),
            left_child: Vec::new(),
            right_child: Vec::new(),
            left_value: Vec::new(),
            right_value: Vec::new(),
            default_left: Vec::new(),
            is_categorical: Vec::new(),
            has_linear_leaf: Vec::new(),
            bitset_offsets: vec![0],
            bitsets: Vec::new(),
        };
        match (&self.class_trees, &self.baseline_predictions) {
            (Some(class_trees), Some(baselines)) => {
                arrays.output_count = class_trees.len();
                arrays.baselines = baselines.clone();
                for (class_index, trees) in class_trees.iter().enumerate() {
                    for tree in trees {
                        arrays.push_tree(tree, class_index as u32);
                    }
                }
            }
            _ => {
                for tree in &self.trees {
                    arrays.push_tree(tree, 0);
                }
            }
        }
        arrays
    }

    pub fn predict_row_stub(&self, features: &[f32]) -> PredictorResult<f32> {
        self.predict_row(features)
    }

    pub fn predict_batch_stub(&self, rows: &[Vec<f32>]) -> PredictorResult<Vec<f32>> {
        self.predict_batch(rows)
    }

    /// Apply objective-specific post-transform to a raw prediction.
    /// - `"squared_error"`, `"queryrmse"`, ranking objectives: identity.
    /// - `"binary_crossentropy"`: sigmoid (logit → probability).
    /// - `"poisson"` / `"gamma"` / `"tweedie"`: `exp` (log-link → mean μ).
    ///   η is clamped to [-50, 50] to keep μ in finite f32 range, mirroring
    ///   the training-side clamp in `glm_clamp_exp`.
    #[inline]
    fn post_transform(&self, raw: f32) -> f32 {
        self.post_transform.apply(raw)
    }

    /// Predict raw logits (before post-transform).
    pub fn predict_row_raw(&self, features: &[f32]) -> PredictorResult<f32> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use multiclass prediction methods for multi-class models".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        if features.len() != feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature length {} does not match model feature_count {}",
                features.len(),
                feature_count
            )));
        }
        self.predict_row_with_feature_count(features, feature_count)
    }

    // -- Multi-class prediction ------------------------------------------------

    /// Predict K probabilities per row (softmax-normalized).
    /// Returns a flat `Vec<f32>` of length `n_rows * K` in row-major order:
    /// `[row0_class0, row0_class1, ..., row0_classK-1, row1_class0, ...]`
    pub fn predict_batch_multiclass(&self, rows: &[Vec<f32>]) -> PredictorResult<Vec<f32>> {
        let k = self.num_classes.ok_or_else(|| {
            PredictorError::ContractViolation(
                "predict_batch_multiclass called on single-output model".to_string(),
            )
        })?;
        if rows.is_empty() {
            return Err(PredictorError::InvalidInput(
                "rows cannot be empty".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        for row in rows {
            if row.len() != feature_count {
                return Err(PredictorError::InvalidInput(format!(
                    "feature length {} does not match model feature_count {}",
                    row.len(),
                    feature_count
                )));
            }
        }
        let baselines = self.baseline_predictions.as_ref().unwrap();
        let class_trees = self.class_trees.as_ref().unwrap();

        let predict_row = |features: &[f32]| -> PredictorResult<Vec<f32>> {
            let mut logits = baselines.clone();
            for (class_k, trees) in class_trees.iter().enumerate() {
                for tree in trees {
                    logits[class_k] +=
                        predict_tree_contribution(tree, features, self.use_float_thresholds);
                }
            }
            softmax_in_place(&mut logits);
            Ok(logits)
        };

        let output_count = rows.len().checked_mul(k).ok_or_else(|| {
            PredictorError::InvalidInput(format!(
                "row_count * num_classes overflows usize ({} * {k})",
                rows.len()
            ))
        })?;
        let mut output = Vec::with_capacity(output_count);
        if should_parallel_predict_batch(rows.len(), class_trees.iter().map(|t| t.len()).sum()) {
            let results: PredictorResult<Vec<Vec<f32>>> =
                rows.par_iter().map(|row| predict_row(row)).collect();
            for probs in results? {
                output.extend_from_slice(&probs);
            }
        } else {
            for row in rows {
                let probs = predict_row(row)?;
                output.extend_from_slice(&probs);
            }
        }
        Ok(output)
    }

    /// Multi-class prediction from a flat row-major dense slice.
    /// Returns a flat `Vec<f32>` of length `row_count * K`.
    pub fn predict_batch_dense_multiclass(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
    ) -> PredictorResult<Vec<f32>> {
        if !self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "predict_batch_dense_multiclass called on single-output model".to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        if values.len() != expected_elements {
            return Err(PredictorError::InvalidInput(format!(
                "values length {} does not match row_count * feature_count {}",
                values.len(),
                expected_elements
            )));
        }

        let k = self.num_classes.unwrap(); // already validated is_multiclass above
        let baselines = self.baseline_predictions.as_ref().unwrap();
        let class_trees = self.class_trees.as_ref().unwrap();
        let use_float = self.use_float_thresholds;

        let predict_row_from_slice = |features: &[f32]| -> PredictorResult<Vec<f32>> {
            let mut logits = baselines.clone();
            for (class_k, trees) in class_trees.iter().enumerate() {
                for tree in trees {
                    logits[class_k] += predict_tree_contribution(tree, features, use_float);
                }
            }
            softmax_in_place(&mut logits);
            Ok(logits)
        };

        let total_trees: usize = class_trees.iter().map(|t| t.len()).sum();
        let output_count = row_count.checked_mul(k).ok_or_else(|| {
            PredictorError::InvalidInput(format!(
                "row_count * num_classes overflows usize ({row_count} * {k})"
            ))
        })?;
        if row_count >= MIN_QUICKSCORER_ROWS
            && let Some(class_qs) = self.get_or_init_class_quickscorers()
        {
            return Ok(eval_hybrid_dense_multiclass(
                class_qs,
                class_trees,
                baselines,
                values,
                row_count,
                feature_count,
                use_float,
            ));
        }
        let mut output = Vec::with_capacity(output_count);
        if should_parallel_predict_batch(row_count, total_trees) {
            let results: PredictorResult<Vec<Vec<f32>>> = (0..row_count)
                .into_par_iter()
                .map(|i| {
                    let row = &values[i * feature_count..(i + 1) * feature_count];
                    predict_row_from_slice(row)
                })
                .collect();
            for probs in results? {
                output.extend_from_slice(&probs);
            }
        } else {
            for i in 0..row_count {
                let row = &values[i * feature_count..(i + 1) * feature_count];
                let probs = predict_row_from_slice(row)?;
                output.extend_from_slice(&probs);
            }
        }
        Ok(output)
    }

    /// Multi-class prediction from a flat row-major dense slice with optional
    /// `num_iteration` truncation (per-class trees) and optional raw-logit output.
    pub fn predict_batch_dense_multiclass_with_options(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PredictorResult<Vec<f32>> {
        if !raw && num_iteration.is_none() {
            return self.predict_batch_dense_multiclass(values, row_count, feature_count);
        }
        if !self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "predict_batch_dense_multiclass_with_options called on single-output model"
                    .to_string(),
            ));
        }
        let model_feature_count = self.metadata.feature_names.len();
        if feature_count != model_feature_count {
            return Err(PredictorError::InvalidInput(format!(
                "feature_count {} does not match model feature_count {}",
                feature_count, model_feature_count
            )));
        }
        let expected_elements = checked_predictor_dense_element_count(row_count, feature_count)?;
        if values.len() != expected_elements {
            return Err(PredictorError::InvalidInput(format!(
                "values length {} does not match row_count * feature_count {}",
                values.len(),
                expected_elements
            )));
        }
        let k = self.num_classes.unwrap();
        let baselines = self.baseline_predictions.as_ref().unwrap();
        let class_trees = self.class_trees.as_ref().unwrap();
        let use_float = self.use_float_thresholds;
        let eval_row = |features: &[f32]| -> Vec<f32> {
            let mut logits = baselines.clone();
            for (class_k, trees) in class_trees.iter().enumerate() {
                let limit = num_iteration.map_or(trees.len(), |n| n.min(trees.len()));
                for tree in &trees[..limit] {
                    logits[class_k] += predict_tree_contribution(tree, features, use_float);
                }
            }
            if !raw {
                softmax_in_place(&mut logits);
            }
            logits
        };
        let total_trees: usize = class_trees
            .iter()
            .map(|t| num_iteration.map_or(t.len(), |n| n.min(t.len())))
            .sum();
        let output_count = row_count.checked_mul(k).ok_or_else(|| {
            PredictorError::InvalidInput(format!(
                "row_count * num_classes overflows usize ({row_count} * {k})"
            ))
        })?;
        let mut output = Vec::with_capacity(output_count);
        if should_parallel_predict_batch(row_count, total_trees) {
            let results: Vec<Vec<f32>> = (0..row_count)
                .into_par_iter()
                .map(|i| eval_row(&values[i * feature_count..(i + 1) * feature_count]))
                .collect();
            for row_out in results {
                output.extend_from_slice(&row_out);
            }
        } else {
            for i in 0..row_count {
                let row_out = eval_row(&values[i * feature_count..(i + 1) * feature_count]);
                output.extend_from_slice(&row_out);
            }
        }
        Ok(output)
    }

    /// Predict raw logits in batch (before post-transform).
    pub fn predict_batch_raw(&self, rows: &[Vec<f32>]) -> PredictorResult<Vec<f32>> {
        if self.is_multiclass() {
            return Err(PredictorError::ContractViolation(
                "use multiclass prediction methods for multi-class models".to_string(),
            ));
        }
        if rows.is_empty() {
            return Err(PredictorError::InvalidInput(
                "rows cannot be empty".to_string(),
            ));
        }
        let feature_count = self.metadata.feature_names.len();
        for row in rows {
            if row.len() != feature_count {
                return Err(PredictorError::InvalidInput(format!(
                    "feature length {} does not match model feature_count {}",
                    row.len(),
                    feature_count
                )));
            }
        }
        if should_parallel_predict_batch(rows.len(), self.trees.len()) {
            rows.par_iter()
                .map(|row| self.predict_row_with_feature_count(row, feature_count))
                .collect()
        } else {
            rows.iter()
                .map(|row| self.predict_row_with_feature_count(row, feature_count))
                .collect()
        }
    }
}

/// Numerically stable sigmoid: avoids overflow for large negative inputs.
#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn should_parallel_predict_batch(row_count: usize, tree_count: usize) -> bool {
    row_count >= PARALLEL_PREDICT_MIN_ROWS
        && row_count.saturating_mul(tree_count.max(1)) >= PARALLEL_PREDICT_MIN_WORK_ITEMS
}

fn required_single_section(
    sections: &[ModelArtifactSection],
    kind: ModelSectionKind,
) -> PredictorResult<&ModelArtifactSection> {
    optional_single_section(sections, kind)?.ok_or_else(|| {
        PredictorError::ContractViolation(format!(
            "model artifact missing required {:?} section",
            kind
        ))
    })
}

fn optional_single_section(
    sections: &[ModelArtifactSection],
    kind: ModelSectionKind,
) -> PredictorResult<Option<&ModelArtifactSection>> {
    let mut found = None;
    for section in sections {
        if section.descriptor.kind != kind {
            continue;
        }
        if found.is_some() {
            return Err(PredictorError::ContractViolation(format!(
                "model artifact contains duplicate required {:?} sections",
                kind
            )));
        }
        found = Some(section);
    }
    Ok(found)
}

fn resolve_predictor_layout(
    sections: &[ModelArtifactSection],
    metadata_feature_count: usize,
) -> PredictorResult<PredictorLayoutPayload> {
    if let Some(section) = optional_single_section(sections, ModelSectionKind::PredictorLayout)? {
        return decode_predictor_layout_payload(&section.payload);
    }

    if sections.len() == 1 && sections[0].descriptor.kind == ModelSectionKind::Trees {
        return Ok(PredictorLayoutPayload {
            feature_count: metadata_feature_count,
        });
    }

    Err(PredictorError::ContractViolation(
        "model artifact missing required PredictorLayout section".to_string(),
    ))
}

fn decode_predictor_layout_payload(bytes: &[u8]) -> PredictorResult<PredictorLayoutPayload> {
    const LAYOUT_LEN: usize = 12;
    const THRESHOLD_MODE_BIN_INDEX: u32 = 1;
    if bytes.len() != LAYOUT_LEN {
        return Err(PredictorError::ContractViolation(format!(
            "predictor layout payload length {} does not match expected {LAYOUT_LEN}",
            bytes.len()
        )));
    }

    let format_version = read_u32_le(bytes, 0)?;
    if format_version != MODEL_FORMAT_V1 {
        return Err(PredictorError::ContractViolation(format!(
            "unsupported predictor layout format version {format_version}"
        )));
    }

    let feature_count = read_u32_le(bytes, 4)? as usize;
    let threshold_mode = read_u32_le(bytes, 8)?;
    if threshold_mode != THRESHOLD_MODE_BIN_INDEX {
        return Err(PredictorError::ContractViolation(format!(
            "unsupported predictor layout threshold mode {threshold_mode}"
        )));
    }

    Ok(PredictorLayoutPayload { feature_count })
}

fn decode_trained_model_payload(
    bytes: &[u8],
) -> PredictorResult<(usize, f32, Vec<PredictorStump>)> {
    const HEADER_SIZE: usize = 16;
    const STUMP_SIZE: usize = 32;
    if bytes.len() < HEADER_SIZE {
        return Err(PredictorError::ContractViolation(
            "model payload too small".to_string(),
        ));
    }

    let format_version = read_u32_le(bytes, 0)?;
    if format_version != MODEL_FORMAT_V1 {
        return Err(PredictorError::ContractViolation(format!(
            "unsupported model payload format version {format_version}"
        )));
    }
    let feature_count = read_u32_le(bytes, 4)? as usize;
    let stump_count = read_u32_le(bytes, 8)? as usize;
    let baseline_prediction = read_f32_le(bytes, 12)?;

    if feature_count == 0 || feature_count > MAX_MODEL_FEATURES {
        return Err(PredictorError::ContractViolation(format!(
            "trees payload feature_count {feature_count} must be in [1, {MAX_MODEL_FEATURES}]"
        )));
    }
    if stump_count > MAX_MODEL_STUMPS {
        return Err(PredictorError::ContractViolation(format!(
            "trees payload stump count {stump_count} exceeds maximum {MAX_MODEL_STUMPS}"
        )));
    }
    if !baseline_prediction.is_finite() {
        return Err(PredictorError::ContractViolation(
            "trees payload baseline_prediction must be finite".to_string(),
        ));
    }

    let expected_len = HEADER_SIZE
        .checked_add(stump_count.checked_mul(STUMP_SIZE).ok_or_else(|| {
            PredictorError::ContractViolation("stump payload length overflow".to_string())
        })?)
        .ok_or_else(|| PredictorError::ContractViolation("payload length overflow".to_string()))?;
    if bytes.len() != expected_len {
        return Err(PredictorError::ContractViolation(format!(
            "model payload length {} does not match expected {}",
            bytes.len(),
            expected_len
        )));
    }

    let mut stumps = Vec::with_capacity(stump_count);
    for stump_index in 0..stump_count {
        let base = HEADER_SIZE + stump_index * STUMP_SIZE;
        let node_id = read_u32_le(bytes, base)?;
        let feature_index = read_u32_le(bytes, base + 4)?;
        let threshold_bin = read_u16_le(bytes, base + 8)?;
        let stump_flags = read_u16_le(bytes, base + 10)?;
        if stump_flags & !3 != 0 {
            return Err(PredictorError::ContractViolation(format!(
                "stump {stump_index} contains unsupported flags {stump_flags:#x}"
            )));
        }
        let default_left = (stump_flags & 1) != 0;
        let is_categorical = (stump_flags & 2) != 0;
        let gain = read_f32_le(bytes, base + 12)?;
        let left_leaf_value = read_f32_le(bytes, base + 16)?;
        let right_leaf_value = read_f32_le(bytes, base + 20)?;
        if feature_index as usize >= feature_count {
            return Err(PredictorError::ContractViolation(format!(
                "stump {stump_index} split feature_index {feature_index} exceeds model feature_count {feature_count}"
            )));
        }
        if !gain.is_finite() || !left_leaf_value.is_finite() || !right_leaf_value.is_finite() {
            return Err(PredictorError::ContractViolation(format!(
                "stump {stump_index} contains non-finite gain or leaf value"
            )));
        }
        stumps.push(PredictorStump {
            node_id,
            feature_index,
            threshold_bin,
            default_left,
            is_categorical,
            categorical_bitset: None, // populated from NativeCategoricalSplits section
            gain,
            left_leaf_value,
            right_leaf_value,
            left_linear: None,  // populated from LinearLeafCoefficients section
            right_linear: None, // populated from LinearLeafCoefficients section
        });
    }

    Ok((feature_count, baseline_prediction, stumps))
}

const TREE_NODE_STRIDE: u32 = 1 << 20;

fn decode_tree_node_id(node_id: u32) -> (u32, u32) {
    (node_id / TREE_NODE_STRIDE, node_id % TREE_NODE_STRIDE)
}

fn linear_leaf_to_compact(ll: &alloygbm_core::LinearLeaf) -> LinearLeafCompact {
    LinearLeafCompact {
        intercept: ll.intercept,
        weights: ll.weights.to_vec(),
        feature_indices: ll.regressor_features.iter().map(|&f| f as usize).collect(),
        feature_means: ll.feature_means.to_vec(),
        feature_inv_stds: ll.feature_inv_stds.to_vec(),
    }
}

fn validate_linear_leaf_features(
    leaf: &alloygbm_core::LinearLeaf,
    feature_count: usize,
    stump_index: u32,
) -> PredictorResult<()> {
    for &feature_index in &leaf.regressor_features {
        if feature_index as usize >= feature_count {
            return Err(PredictorError::ContractViolation(format!(
                "linear leaf stump index {stump_index} regressor feature_index {feature_index} exceeds model feature_count {feature_count}"
            )));
        }
    }
    Ok(())
}

/// Build predictor trees and a parallel `Vec<u32>` of source tree_ids
/// (one per built tree, in the same order). The tree_ids let callers
/// overlay per-tree-id state — most notably DART tree weights —
/// without re-grouping stumps.
fn build_predictor_trees(
    stumps: &[PredictorStump],
) -> PredictorResult<(Vec<PredictorTree>, Vec<u32>)> {
    let mut grouped_by_tree: BTreeMap<u32, Vec<(u32, &PredictorStump)>> = BTreeMap::new();
    for stump in stumps {
        let (tree_id, local_node_id) = decode_tree_node_id(stump.node_id);
        grouped_by_tree
            .entry(tree_id)
            .or_default()
            .push((local_node_id, stump));
    }

    let mut trees = Vec::with_capacity(grouped_by_tree.len());
    let mut tree_ids = Vec::with_capacity(grouped_by_tree.len());
    for (tree_id, nodes) in grouped_by_tree {
        let mut compact_index_by_local_id = BTreeMap::new();
        for (compact_index, (local_node_id, _)) in nodes.iter().enumerate() {
            let required_node_slots = *local_node_id as usize + 1;
            if required_node_slots > MAX_TREE_NODE_SLOTS {
                return Err(PredictorError::ContractViolation(format!(
                    "tree {tree_id} local node_id {local_node_id} requires {required_node_slots} predictor node slots, exceeds predictor tree node slot limit {MAX_TREE_NODE_SLOTS}"
                )));
            }
            if compact_index_by_local_id
                .insert(*local_node_id, compact_index as u32)
                .is_some()
            {
                return Err(PredictorError::ContractViolation(format!(
                    "tree {tree_id} contains duplicate local node_id {local_node_id}"
                )));
            }
        }

        let mut compact_nodes = Vec::with_capacity(nodes.len());
        let mut categorical_bitsets = Vec::new();
        let mut linear_leaves = Vec::new();
        for (local_node_id, stump) in nodes {
            let left_local_id = local_node_id
                .checked_mul(2)
                .and_then(|id| id.checked_add(1));
            let right_local_id = local_node_id
                .checked_mul(2)
                .and_then(|id| id.checked_add(2));
            let left_child = left_local_id
                .and_then(|id| compact_index_by_local_id.get(&id).copied())
                .unwrap_or(NO_COMPACT_INDEX);
            let right_child = right_local_id
                .and_then(|id| compact_index_by_local_id.get(&id).copied())
                .unwrap_or(NO_COMPACT_INDEX);

            let categorical_index =
                stump
                    .categorical_bitset
                    .as_ref()
                    .map_or(NO_COMPACT_INDEX, |bitset| {
                        let index = categorical_bitsets.len() as u32;
                        categorical_bitsets.push(bitset.clone());
                        index
                    });
            let left_linear_index = stump.left_linear.as_ref().map_or(NO_COMPACT_INDEX, |leaf| {
                let index = linear_leaves.len() as u32;
                linear_leaves.push(leaf.clone());
                index
            });
            let right_linear_index = stump
                .right_linear
                .as_ref()
                .map_or(NO_COMPACT_INDEX, |leaf| {
                    let index = linear_leaves.len() as u32;
                    linear_leaves.push(leaf.clone());
                    index
                });
            let mut flags = 0_u8;
            if stump.default_left {
                flags |= NODE_FLAG_DEFAULT_LEFT;
            }
            if stump.is_categorical {
                flags |= NODE_FLAG_CATEGORICAL;
            }

            compact_nodes.push(CompactPredictorNode {
                feature_index: stump.feature_index,
                threshold_bin: stump.threshold_bin as f32,
                left_child,
                right_child,
                left_leaf_value: stump.left_leaf_value,
                right_leaf_value: stump.right_leaf_value,
                categorical_index,
                left_linear_index,
                right_linear_index,
                flags,
            });
        }
        trees.push(CompactPredictorTree {
            nodes: compact_nodes,
            categorical_bitsets,
            linear_leaves,
            root_index: compact_index_by_local_id
                .get(&0)
                .copied()
                .unwrap_or(NO_COMPACT_INDEX),
            tree_weight: 1.0,
        });
        tree_ids.push(tree_id);
    }

    Ok((trees, tree_ids))
}

/// Apply a `DartTreeWeights` payload (length parallel to `stumps`) onto
/// the per-tree weights of `trees`. Each tree gets the weight of the
/// first stump that maps to it. Returns an error if the payload length
/// doesn't match `stumps`.
fn apply_dart_tree_weights(
    trees: &mut [PredictorTree],
    tree_ids: &[u32],
    stumps: &[PredictorStump],
    weights: &[f32],
) -> PredictorResult<()> {
    if weights.len() != stumps.len() {
        return Err(PredictorError::ContractViolation(format!(
            "DartTreeWeights length {} != stump count {}",
            weights.len(),
            stumps.len()
        )));
    }
    // tree_id -> position in `trees`/`tree_ids`
    let mut tree_index: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, &tid) in tree_ids.iter().enumerate() {
        tree_index.insert(tid, i);
    }
    // First stump for each tree_id — its weight is the per-tree weight.
    let mut seen: BTreeMap<u32, ()> = BTreeMap::new();
    for (stump_idx, stump) in stumps.iter().enumerate() {
        let (tid, _) = decode_tree_node_id(stump.node_id);
        if seen.insert(tid, ()).is_some() {
            continue;
        }
        if let Some(&ti) = tree_index.get(&tid) {
            trees[ti].tree_weight = weights[stump_idx];
        }
    }
    Ok(())
}

fn read_u32_le(bytes: &[u8], start: usize) -> PredictorResult<u32> {
    let end = start + 4;
    if end > bytes.len() {
        return Err(PredictorError::ContractViolation(
            "unexpected end of payload when reading u32".to_string(),
        ));
    }
    Ok(u32::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
    ]))
}

fn read_u16_le(bytes: &[u8], start: usize) -> PredictorResult<u16> {
    let end = start + 2;
    if end > bytes.len() {
        return Err(PredictorError::ContractViolation(
            "unexpected end of payload when reading u16".to_string(),
        ));
    }
    Ok(u16::from_le_bytes([bytes[start], bytes[start + 1]]))
}

fn read_f32_le(bytes: &[u8], start: usize) -> PredictorResult<f32> {
    let end = start + 4;
    if end > bytes.len() {
        return Err(PredictorError::ContractViolation(
            "unexpected end of payload when reading f32".to_string(),
        ));
    }
    Ok(f32::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
    ]))
}

fn softmax_in_place(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for logit in logits.iter_mut() {
        *logit = (*logit - max).exp();
        sum += *logit;
    }
    if sum > 0.0 {
        for logit in logits.iter_mut() {
            *logit /= sum;
        }
    }
}

/// Decode a MultiClassTrees section payload.
/// Returns `(num_classes, feature_count, baselines, per_class_stumps)`.
fn decode_multiclass_trees_payload(bytes: &[u8]) -> PredictorResult<MultiClassTreesPayload> {
    const MC_HEADER_SIZE: usize = 12;
    const STUMP_SIZE: usize = 32;

    if bytes.len() < MC_HEADER_SIZE {
        return Err(PredictorError::ContractViolation(
            "multiclass trees payload too small".to_string(),
        ));
    }

    let format_version = read_u32_le(bytes, 0)?;
    if format_version != MODEL_FORMAT_V1 {
        return Err(PredictorError::ContractViolation(format!(
            "unsupported multiclass trees format version {format_version}"
        )));
    }
    let num_classes = read_u32_le(bytes, 4)? as usize;
    let feature_count = read_u32_le(bytes, 8)? as usize;

    if !(2..=MAX_MODEL_CLASSES).contains(&num_classes) {
        return Err(PredictorError::ContractViolation(format!(
            "multiclass payload num_classes {num_classes} must be in [2, {MAX_MODEL_CLASSES}]"
        )));
    }
    if feature_count == 0 || feature_count > MAX_MODEL_FEATURES {
        return Err(PredictorError::ContractViolation(format!(
            "multiclass payload feature_count {feature_count} must be in [1, {MAX_MODEL_FEATURES}]"
        )));
    }

    let baselines_start = MC_HEADER_SIZE;
    let class_bytes = num_classes.checked_mul(4).ok_or_else(|| {
        PredictorError::ContractViolation("multiclass class table length overflow".to_string())
    })?;
    let baselines_end = baselines_start.checked_add(class_bytes).ok_or_else(|| {
        PredictorError::ContractViolation("multiclass baseline offset overflow".to_string())
    })?;
    if bytes.len() < baselines_end {
        return Err(PredictorError::ContractViolation(
            "multiclass trees payload too small for baselines".to_string(),
        ));
    }
    let mut baselines = Vec::with_capacity(num_classes);
    for k in 0..num_classes {
        let baseline = read_f32_le(bytes, baselines_start + k * 4)?;
        if !baseline.is_finite() {
            return Err(PredictorError::ContractViolation(format!(
                "multiclass baseline {k} must be finite"
            )));
        }
        baselines.push(baseline);
    }

    let counts_start = baselines_end;
    let counts_end = counts_start.checked_add(class_bytes).ok_or_else(|| {
        PredictorError::ContractViolation("multiclass stump count offset overflow".to_string())
    })?;
    if bytes.len() < counts_end {
        return Err(PredictorError::ContractViolation(
            "multiclass trees payload too small for stump counts".to_string(),
        ));
    }
    let mut stump_counts = Vec::with_capacity(num_classes);
    for k in 0..num_classes {
        stump_counts.push(read_u32_le(bytes, counts_start + k * 4)? as usize);
    }

    let total_stumps = stump_counts.iter().try_fold(0usize, |total, &count| {
        total.checked_add(count).ok_or_else(|| {
            PredictorError::ContractViolation("multiclass stump count overflow".to_string())
        })
    })?;
    if total_stumps > MAX_MODEL_STUMPS {
        return Err(PredictorError::ContractViolation(format!(
            "multiclass stump count {total_stumps} exceeds maximum {MAX_MODEL_STUMPS}"
        )));
    }
    let stumps_start = counts_end;
    let stump_bytes = total_stumps.checked_mul(STUMP_SIZE).ok_or_else(|| {
        PredictorError::ContractViolation("multiclass stump payload length overflow".to_string())
    })?;
    let expected_len = stumps_start.checked_add(stump_bytes).ok_or_else(|| {
        PredictorError::ContractViolation("multiclass payload length overflow".to_string())
    })?;
    if bytes.len() != expected_len {
        return Err(PredictorError::ContractViolation(format!(
            "multiclass trees payload length {} does not match expected {expected_len}",
            bytes.len()
        )));
    }

    let mut per_class_stumps = Vec::with_capacity(num_classes);
    let mut offset = stumps_start;
    for &count in stump_counts.iter().take(num_classes) {
        let mut stumps = Vec::with_capacity(count);
        for _ in 0..count {
            let node_id = read_u32_le(bytes, offset)?;
            let feature_index = read_u32_le(bytes, offset + 4)?;
            let threshold_bin = read_u16_le(bytes, offset + 8)?;
            let flags = read_u16_le(bytes, offset + 10)?;
            if flags & !3 != 0 {
                return Err(PredictorError::ContractViolation(format!(
                    "multiclass stump contains unsupported flags {flags:#x}"
                )));
            }
            let default_left = (flags & 1) != 0;
            let is_categorical = (flags & 2) != 0;
            let gain = read_f32_le(bytes, offset + 12)?;
            let left_leaf_value = read_f32_le(bytes, offset + 16)?;
            let right_leaf_value = read_f32_le(bytes, offset + 20)?;

            if feature_index as usize >= feature_count {
                return Err(PredictorError::ContractViolation(format!(
                    "multiclass stump split feature_index {feature_index} exceeds model feature_count {feature_count}"
                )));
            }
            if !gain.is_finite() || !left_leaf_value.is_finite() || !right_leaf_value.is_finite() {
                return Err(PredictorError::ContractViolation(
                    "multiclass stump contains non-finite gain or leaf value".to_string(),
                ));
            }

            stumps.push(PredictorStump {
                node_id,
                feature_index,
                threshold_bin,
                default_left,
                is_categorical,
                categorical_bitset: None,
                gain,
                left_leaf_value,
                right_leaf_value,
                left_linear: None,  // populated from LinearLeafCoefficients section
                right_linear: None, // populated from LinearLeafCoefficients section
            });
            offset += STUMP_SIZE;
        }
        per_class_stumps.push(stumps);
    }

    Ok((num_classes, feature_count, baselines, per_class_stumps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloygbm_backend_cpu::CpuBackend;
    use alloygbm_core::{
        BinnedMatrix, BoostingMode, CATEGORICAL_STATE_FORMAT_V1, CategoricalStatePayloadV1,
        DartNormalize, DartSampleType, DatasetMatrix, Device, LeafModelKind, ModelSectionKind,
        TrainParams, TrainingDataset, TreeGrowth, serialize_model_artifact_v1,
    };
    use alloygbm_core::{LeafValue, LinearLeaf, NodeStats, SplitCandidate};
    use alloygbm_engine::{SquaredErrorObjective, TrainedModel, TrainedStump, Trainer};

    #[test]
    fn compact_predictor_node_stays_within_inline_size_budget() {
        assert_eq!(std::mem::size_of::<CompactPredictorNode>(), 40);
    }

    #[test]
    fn dense_prediction_rejects_element_count_overflow() {
        let predictor = Predictor::new(ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string(), "f1".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        });

        let err = predictor
            .predict_batch_dense(&[], usize::MAX, 2)
            .expect_err("overflowing dense dimensions must fail");
        assert!(err.to_string().contains("row_count * feature_count"));

        let err = predictor
            .predict_batch_dense_bytes(&[], usize::MAX, 2)
            .expect_err("overflowing dense byte dimensions must fail");
        assert!(err.to_string().contains("row_count * feature_count"));
    }

    #[test]
    fn compact_predictor_tree_keeps_rare_payloads_in_side_tables() {
        let linear_leaf = LinearLeafCompact {
            intercept: 0.5,
            weights: vec![1.25],
            feature_indices: vec![0],
            feature_means: vec![0.0],
            feature_inv_stds: vec![1.0],
        };
        let tree = CompactPredictorTree {
            nodes: Vec::new(),
            categorical_bitsets: vec![vec![0b0000_0101]],
            linear_leaves: vec![linear_leaf.clone()],
            root_index: NO_COMPACT_INDEX,
            tree_weight: 1.0,
        };

        assert_eq!(tree.categorical_bitsets, vec![vec![0b0000_0101]]);
        assert_eq!(tree.linear_leaves, vec![linear_leaf]);
    }

    #[test]
    fn sparse_right_spine_loads_only_populated_compact_nodes() {
        let mut local_node_id = 0_u32;
        let mut stumps = Vec::new();
        for _ in 0..16 {
            stumps.push(PredictorStump {
                node_id: local_node_id,
                feature_index: 0,
                threshold_bin: 0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                gain: 1.0,
                left_leaf_value: -0.25,
                right_leaf_value: 0.25,
                left_linear: None,
                right_linear: None,
            });
            local_node_id = local_node_id * 2 + 2;
        }

        let (trees, tree_ids) = build_predictor_trees(&stumps).expect("spine loads");

        assert_eq!(tree_ids, vec![0]);
        assert_eq!(trees[0].nodes.len(), 16);
        assert_eq!(trees[0].root_index, 0);
        for (index, node) in trees[0].nodes.iter().enumerate() {
            assert_eq!(node.left_child, NO_COMPACT_INDEX);
            let expected_right = if index + 1 < trees[0].nodes.len() {
                (index + 1) as u32
            } else {
                NO_COMPACT_INDEX
            };
            assert_eq!(node.right_child, expected_right);
        }
        assert_eq!(local_node_id, 131_070);
    }

    #[test]
    fn loaded_compact_tree_indexes_categorical_and_linear_side_tables() {
        let linear_leaf = LinearLeafCompact {
            intercept: 0.5,
            weights: vec![1.25],
            feature_indices: vec![0],
            feature_means: vec![0.0],
            feature_inv_stds: vec![1.0],
        };
        let stump = PredictorStump {
            node_id: 0,
            feature_index: 0,
            threshold_bin: 0,
            default_left: true,
            is_categorical: true,
            categorical_bitset: Some(vec![0b0000_0101]),
            gain: 1.0,
            left_leaf_value: -0.25,
            right_leaf_value: 0.25,
            left_linear: Some(linear_leaf.clone()),
            right_linear: None,
        };

        let (trees, _) = build_predictor_trees(&[stump]).expect("tree loads");
        let tree = &trees[0];
        let node = tree.nodes[0];

        assert_eq!(node.categorical_index, 0);
        assert_eq!(node.left_linear_index, 0);
        assert_eq!(node.right_linear_index, NO_COMPACT_INDEX);
        assert_eq!(tree.categorical_bitsets, vec![vec![0b0000_0101]]);
        assert_eq!(tree.linear_leaves, vec![linear_leaf]);
    }

    fn predictor_stub() -> Predictor {
        let metadata = ModelMetadata {
            requires_init_score: false,
            format_version: 1,
            feature_names: vec!["f0".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        };
        Predictor::new(metadata)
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

    fn fixture_rows(dataset: &TrainingDataset) -> Vec<Vec<f32>> {
        dataset
            .matrix
            .values
            .chunks(dataset.matrix.feature_count)
            .map(|row| row.to_vec())
            .collect()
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
            leaf_solver: alloygbm_core::LeafSolverKind::Standard,
            dro_config: None,
            leaf_model: LeafModelKind::Constant,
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

    fn train_engine_model() -> (alloygbm_engine::TrainedModel, TrainingDataset) {
        let dataset = quality_fixture_dataset();
        let binned = quality_fixture_binned_matrix();
        let trainer = Trainer::new(fixture_params()).expect("params are valid");
        let backend = CpuBackend;
        let model = trainer
            .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 2)
            .expect("training succeeds");
        (model, dataset)
    }

    fn strict_artifact_payloads() -> (ModelMetadata, Vec<u8>, Vec<u8>) {
        let (engine_model, _) = train_engine_model();
        let strict_artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let parsed = alloygbm_core::deserialize_model_artifact_v1(&strict_artifact)
            .expect("strict artifact parses");
        let trees_payload = parsed
            .sections
            .iter()
            .find(|section| section.descriptor.kind == ModelSectionKind::Trees)
            .map(|section| section.payload.clone())
            .expect("trees payload exists");
        let layout_payload = parsed
            .sections
            .iter()
            .find(|section| section.descriptor.kind == ModelSectionKind::PredictorLayout)
            .map(|section| section.payload.clone())
            .expect("predictor layout payload exists");
        (parsed.contract.metadata, trees_payload, layout_payload)
    }

    #[test]
    fn predict_leaf_dense_outputs_sum_to_raw_prediction() {
        let (engine_model, dataset) = train_engine_model();
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let rows = fixture_rows(&dataset);
        let feature_count = rows[0].len();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let leaves = predictor
            .predict_leaf_dense(&flat, rows.len(), feature_count)
            .expect("leaf assignments");
        assert!(leaves.tree_count > 0);
        assert_eq!(leaves.leaf_indices.len(), rows.len() * leaves.tree_count);

        let raw = predictor.predict_batch_raw(&rows).expect("raw predictions");
        let n_leaves: Vec<u32> = predictor
            .trees
            .iter()
            .map(|tree| {
                tree_leaf_ordinals(tree)
                    .iter()
                    .filter(|&&o| o != NO_COMPACT_INDEX)
                    .count() as u32
            })
            .collect();
        for (row_index, expected) in raw.iter().enumerate() {
            let span = row_index * leaves.tree_count..(row_index + 1) * leaves.tree_count;
            let total = predictor.baseline_prediction
                + leaves.leaf_outputs[span.clone()].iter().sum::<f32>();
            assert!((total - expected).abs() < 1e-5, "{total} vs {expected}");
            for (tree_index, leaf) in leaves.leaf_indices[span].iter().enumerate() {
                assert!(*leaf < n_leaves[tree_index].max(1));
            }
        }
        // Rows that agree on every leaf get the same per-tree outputs.
        let distinct: std::collections::BTreeSet<Vec<u32>> = leaves
            .leaf_indices
            .chunks(leaves.tree_count)
            .map(<[u32]>::to_vec)
            .collect();
        assert!(
            distinct.len() > 1,
            "fixture rows should land in different leaves"
        );
    }

    #[test]
    fn tree_arrays_walk_reproduces_raw_predictions() {
        let (engine_model, dataset) = train_engine_model();
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let arrays = predictor.tree_arrays();
        assert_eq!(arrays.output_count, 1);
        assert_eq!(arrays.tree_offsets.len(), arrays.tree_root.len() + 1);
        assert_eq!(arrays.bitset_offsets.len(), arrays.feature_index.len() + 1);
        assert!(arrays.has_linear_leaf.iter().all(|&flag| flag == 0));
        let rows = fixture_rows(&dataset);
        let raw = predictor.predict_batch_raw(&rows).expect("raw predictions");
        for (row, expected) in rows.iter().zip(raw) {
            let mut total = arrays.baselines[0];
            for tree in 0..arrays.tree_root.len() {
                let start = arrays.tree_offsets[tree] as usize;
                let size = arrays.tree_offsets[tree + 1] as usize - start;
                if size == 0 {
                    continue;
                }
                let mut node = arrays.tree_root[tree] as usize;
                loop {
                    let g = start + node;
                    let value = row[arrays.feature_index[g] as usize];
                    let left = if value.is_nan() {
                        arrays.default_left[g] == 1
                    } else if arrays.use_float_thresholds {
                        value < arrays.threshold[g]
                    } else {
                        value <= arrays.threshold[g]
                    };
                    let child = if left {
                        arrays.left_child[g]
                    } else {
                        arrays.right_child[g]
                    } as usize;
                    if child >= size {
                        total += if left {
                            arrays.left_value[g]
                        } else {
                            arrays.right_value[g]
                        };
                        break;
                    }
                    node = child;
                }
            }
            assert!((total - expected).abs() < 1e-5, "{total} vs {expected}");
        }
    }

    #[test]
    fn predict_leaf_dense_rejects_feature_count_mismatch() {
        let predictor = predictor_stub();
        let err = predictor
            .predict_leaf_dense(&[0.0; 3], 1, 3)
            .expect_err("feature mismatch must fail");
        assert!(err.to_string().contains("feature_count"));
    }

    #[test]
    fn predictor_from_artifact_matches_engine_predictions() {
        let (engine_model, dataset) = train_engine_model();
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let rows = fixture_rows(&dataset);

        let engine_predictions = engine_model.predict_batch(&rows).expect("engine predicts");
        let predictor_predictions = predictor.predict_batch(&rows).expect("predictor predicts");
        assert_predictions_close(&predictor_predictions, &engine_predictions);
    }

    #[test]
    fn predictor_replays_artifact_with_optional_categorical_state() {
        let (engine_model, dataset) = train_engine_model();
        let engine_model = engine_model
            .with_categorical_state(Some(CategoricalStatePayloadV1 {
                format_version: CATEGORICAL_STATE_FORMAT_V1,
                leakage_safe_target_encoding: true,
                categorical_feature_indices: vec![1],
            }))
            .expect("categorical state is valid");
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let rows = fixture_rows(&dataset);

        assert!(predictor.categorical_state.is_some());
        let engine_predictions = engine_model.predict_batch(&rows).expect("engine predicts");
        let predictor_predictions = predictor.predict_batch(&rows).expect("predictor predicts");
        assert_predictions_close(&predictor_predictions, &engine_predictions);
    }

    #[test]
    fn predictor_row_matches_engine_prediction() {
        let (engine_model, dataset) = train_engine_model();
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let rows = fixture_rows(&dataset);
        let row = &rows[0];

        let engine_prediction = engine_model.predict_row(row).expect("engine predicts");
        let predictor_prediction = predictor.predict_row(row).expect("predictor predicts");
        assert_eq!(engine_prediction, predictor_prediction);
    }

    #[test]
    fn predictor_accepts_legacy_trees_only_artifact() {
        let (engine_model, dataset) = train_engine_model();
        let strict_artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let parsed = alloygbm_core::deserialize_model_artifact_v1(&strict_artifact)
            .expect("strict artifact parses");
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

        let predictor = Predictor::from_artifact_bytes(&legacy_artifact).expect("legacy parses");
        let rows = fixture_rows(&dataset);
        let engine_predictions = engine_model.predict_batch(&rows).expect("engine predicts");
        let predictor_predictions = predictor.predict_batch(&rows).expect("predictor predicts");
        assert_predictions_close(&predictor_predictions, &engine_predictions);
    }

    #[test]
    fn predictor_rejects_duplicate_required_sections() {
        let (metadata, trees_payload, layout_payload) = strict_artifact_payloads();
        let duplicate_layout_artifact = serialize_model_artifact_v1(
            &metadata,
            &[
                (ModelSectionKind::Trees, trees_payload),
                (ModelSectionKind::PredictorLayout, layout_payload.clone()),
                (ModelSectionKind::PredictorLayout, layout_payload),
            ],
        )
        .expect("duplicate artifact serializes");

        let result = Predictor::from_artifact_bytes(&duplicate_layout_artifact);
        match result {
            Err(PredictorError::ContractViolation(message)) => {
                let parsed =
                    alloygbm_core::deserialize_model_artifact_v1(&duplicate_layout_artifact)
                        .expect("artifact parses");
                let report = alloygbm_core::required_section_compatibility_report(&parsed.sections);
                assert_eq!(
                    message,
                    alloygbm_core::format_required_section_mode_error(report, true)
                );
            }
            other => panic!("expected contract violation, got {other:?}"),
        }
    }

    #[test]
    fn predictor_rejects_non_legacy_missing_predictor_layout_section() {
        let (metadata, trees_payload, _) = strict_artifact_payloads();
        let non_legacy_missing_layout = serialize_model_artifact_v1(
            &metadata,
            &[
                (ModelSectionKind::Trees, trees_payload),
                (ModelSectionKind::ShapAux, vec![9_u8]),
            ],
        )
        .expect("artifact serializes");

        assert!(matches!(
            Predictor::from_artifact_bytes(&non_legacy_missing_layout),
            Err(PredictorError::ContractViolation(_))
        ));
    }

    #[test]
    fn predictor_rejects_missing_trees_section() {
        let (metadata, _, layout_payload) = strict_artifact_payloads();
        let missing_trees = serialize_model_artifact_v1(
            &metadata,
            &[(ModelSectionKind::PredictorLayout, layout_payload)],
        )
        .expect("artifact serializes");

        let result = Predictor::from_artifact_bytes(&missing_trees);
        match result {
            Err(PredictorError::ContractViolation(message)) => {
                let parsed =
                    alloygbm_core::deserialize_model_artifact_v1(&missing_trees).expect("parses");
                let report = alloygbm_core::required_section_compatibility_report(&parsed.sections);
                assert_eq!(
                    message,
                    alloygbm_core::format_required_section_mode_error(report, true)
                );
            }
            other => panic!("expected contract violation, got {other:?}"),
        }
    }

    #[test]
    fn predictor_rejects_excessive_local_node_id() {
        let excessive_local_node_id = 65_536;
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.0,
            feature_count: 1,
            stumps: vec![TrainedStump::new_unweighted(
                SplitCandidate {
                    node_id: excessive_local_node_id,
                    feature_index: 0,
                    threshold_bin: 0,
                    gain: 1.0,
                    default_left: true,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: -1.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 1.0,
                        row_count: 1,
                    },
                    right_stats: NodeStats {
                        grad_sum: 1.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 1.0,
                        row_count: 1,
                    },
                },
                LeafValue::Scalar(-0.1),
                LeafValue::Scalar(0.1),
            )],
            categorical_state: None,
            node_debug_stats: None,
            objective: "squared_error".to_string(),
            native_categorical_feature_indices: Vec::new(),
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: None,
            neutralization_metadata: None,
        };
        let artifact = model.to_artifact_bytes().expect("artifact serializes");

        let result = Predictor::from_artifact_bytes(&artifact);

        match result {
            Err(PredictorError::ContractViolation(message)) => {
                assert!(
                    message.contains("local node_id 65536"),
                    "unexpected error message: {message}"
                );
                assert!(
                    message.contains("exceeds predictor tree node slot limit"),
                    "unexpected error message: {message}"
                );
            }
            other => panic!("expected contract violation, got {other:?}"),
        }
    }

    fn scalar_split(node_id: u32, feature_index: u32, threshold_bin: u16) -> SplitCandidate {
        SplitCandidate {
            node_id,
            feature_index,
            threshold_bin,
            gain: 1.0,
            default_left: true,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 1.0,
                row_count: 1,
            },
            right_stats: NodeStats {
                grad_sum: 1.0,
                hess_sum: 1.0,
                grad_sq_sum: 1.0,
                row_count: 1,
            },
        }
    }

    fn same_tree_depth_model(tree_weight: f32) -> TrainedModel {
        TrainedModel {
            requires_init_score: false,
            baseline_prediction: 1.0,
            feature_count: 2,
            stumps: vec![
                TrainedStump {
                    split: scalar_split(0, 0, 0),
                    left_leaf_value: LeafValue::Scalar(0.25),
                    right_leaf_value: LeafValue::Scalar(-0.5),
                    tree_weight,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: scalar_split(1, 1, 0),
                    left_leaf_value: LeafValue::Scalar(0.75),
                    right_leaf_value: LeafValue::Scalar(-0.25),
                    tree_weight,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: scalar_split(2, 1, 0),
                    left_leaf_value: LeafValue::Scalar(0.4),
                    right_leaf_value: LeafValue::Scalar(-0.2),
                    tree_weight,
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
        }
    }

    fn loaded_same_tree_depth_predictor(tree_weight: f32) -> Predictor {
        let artifact = same_tree_depth_model(tree_weight)
            .to_artifact_bytes()
            .expect("artifact serializes");
        Predictor::from_artifact_bytes(&artifact).expect("predictor loads")
    }

    #[allow(clippy::excessive_precision)]
    fn monotone_rounding_boundary_model() -> TrainedModel {
        TrainedModel {
            requires_init_score: false,
            baseline_prediction: 298353.90625,
            feature_count: 1,
            stumps: vec![
                TrainedStump {
                    split: scalar_split(0, 0, 0),
                    left_leaf_value: LeafValue::Scalar(-833156.0625),
                    right_leaf_value: LeafValue::Scalar(59336.9765625),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: scalar_split(1, 0, 0),
                    left_leaf_value: LeafValue::Scalar(446246.53125),
                    right_leaf_value: LeafValue::Scalar(446246.53125),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: scalar_split(2, 0, 0),
                    left_leaf_value: LeafValue::Scalar(-446246.5),
                    right_leaf_value: LeafValue::Scalar(-446246.5),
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
        }
    }

    fn arbitrary_local_order_model() -> TrainedModel {
        let stump = |local_node_id, left_leaf_value| TrainedStump {
            split: scalar_split(local_node_id, 0, 0),
            left_leaf_value: LeafValue::Scalar(left_leaf_value),
            right_leaf_value: LeafValue::Scalar(0.0),
            tree_weight: 1.0,
            multi_output_leaf_values: None,
        };
        TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.0,
            feature_count: 1,
            stumps: vec![
                stump(3, 0.01),
                stump(1, -1_000_000.0),
                stump(0, 1_000_000.0),
            ],
            categorical_state: None,
            node_debug_stats: None,
            objective: "squared_error".to_string(),
            native_categorical_feature_indices: Vec::new(),
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: None,
            neutralization_metadata: None,
        }
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn monotone_engine_prediction_matches_compact_tree_local_f32_arithmetic() {
        let mut model = monotone_rounding_boundary_model();
        model.stumps.insert(
            1,
            TrainedStump {
                split: scalar_split(TREE_NODE_STRIDE, 0, 0),
                left_leaf_value: LeafValue::Scalar(0.0),
                right_leaf_value: LeafValue::Scalar(0.0),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            },
        );
        let low_tree_contribution = -833156.0625_f32 + 446246.53125_f32;
        let high_tree_contribution = 59336.9765625_f32 + -446246.5_f32;
        assert_eq!(
            low_tree_contribution.to_bits(),
            (-386909.53125_f32).to_bits()
        );
        assert_eq!(
            high_tree_contribution.to_bits(),
            (-386909.53125_f32).to_bits()
        );

        let low_row = [0.0_f32];
        let high_row = [1.0_f32];
        let engine_low = model
            .predict_row(&low_row)
            .expect("engine predicts low row");
        let engine_high = model
            .predict_row(&high_row)
            .expect("engine predicts high row");
        let artifact = model.to_artifact_bytes().expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("predictor loads");
        let artifact_low = predictor
            .predict_row(&low_row)
            .expect("artifact predicts low row");
        let artifact_high = predictor
            .predict_row(&high_row)
            .expect("artifact predicts high row");

        assert!(
            engine_low <= engine_high,
            "increasing boundary inverted: {engine_low} > {engine_high}"
        );
        assert_eq!(engine_low.to_bits(), artifact_low.to_bits());
        assert_eq!(engine_high.to_bits(), artifact_high.to_bits());
        assert_eq!(artifact_low.to_bits(), artifact_high.to_bits());

        let unordered_model = arbitrary_local_order_model();
        let unordered_engine = unordered_model
            .predict_row(&low_row)
            .expect("engine predicts arbitrary local order");
        let unordered_artifact = unordered_model
            .to_artifact_bytes()
            .expect("arbitrary local order artifact serializes");
        let unordered_predictor =
            Predictor::from_artifact_bytes(&unordered_artifact).expect("predictor loads");
        let unordered_compact = unordered_predictor
            .predict_row(&low_row)
            .expect("compact predictor predicts arbitrary local order");
        assert_eq!(unordered_engine.to_bits(), unordered_compact.to_bits());
        assert_eq!(unordered_engine.to_bits(), 0.01_f32.to_bits());
    }

    #[test]
    fn predictor_collapses_same_tree_scalar_deltas() {
        let predictor = loaded_same_tree_depth_predictor(1.0);
        let tree = &predictor.trees[0];

        let root = &tree.nodes[0];
        assert!((root.left_leaf_value - 0.25).abs() < 1e-6);
        assert!((root.right_leaf_value - (-0.5)).abs() < 1e-6);

        let left_child = &tree.nodes[1];
        assert!((left_child.left_leaf_value - 1.0).abs() < 1e-6);
        assert!((left_child.right_leaf_value - 0.0).abs() < 1e-6);

        let right_child = &tree.nodes[2];
        assert!((right_child.left_leaf_value - (-0.1)).abs() < 1e-6);
        assert!((right_child.right_leaf_value - (-0.7)).abs() < 1e-6);

        assert!((predictor.predict_row(&[0.0, 0.0]).unwrap() - 2.0).abs() < 1e-6);
        assert!((predictor.predict_row(&[0.0, 2.0]).unwrap() - 1.0).abs() < 1e-6);
        assert!((predictor.predict_row(&[2.0, 0.0]).unwrap() - 0.9).abs() < 1e-6);
        assert!((predictor.predict_row(&[2.0, 2.0]).unwrap() - 0.3).abs() < 1e-6);
    }

    #[test]
    fn predictor_collapses_dart_weighted_same_tree_deltas() {
        let predictor = loaded_same_tree_depth_predictor(0.5);
        let tree = &predictor.trees[0];

        let root = &tree.nodes[0];
        assert!((root.left_leaf_value - 0.125).abs() < 1e-6);
        assert!((root.right_leaf_value - (-0.25)).abs() < 1e-6);

        let left_child = &tree.nodes[1];
        assert!((left_child.left_leaf_value - 0.5).abs() < 1e-6);
        assert!((left_child.right_leaf_value - 0.0).abs() < 1e-6);

        let right_child = &tree.nodes[2];
        assert!((right_child.left_leaf_value - (-0.05)).abs() < 1e-6);
        assert!((right_child.right_leaf_value - (-0.35)).abs() < 1e-6);

        assert!((predictor.predict_row(&[0.0, 0.0]).unwrap() - 1.5).abs() < 1e-6);
        assert!((predictor.predict_row(&[0.0, 2.0]).unwrap() - 1.0).abs() < 1e-6);
        assert!((predictor.predict_row(&[2.0, 0.0]).unwrap() - 0.95).abs() < 1e-6);
        assert!((predictor.predict_row(&[2.0, 2.0]).unwrap() - 0.65).abs() < 1e-6);
    }

    #[test]
    fn predictor_rejects_split_feature_index_at_load() {
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.0,
            feature_count: 1,
            stumps: vec![TrainedStump::new_unweighted(
                scalar_split(0, 0, 0),
                LeafValue::Scalar(-0.1),
                LeafValue::Scalar(0.1),
            )],
            categorical_state: None,
            node_debug_stats: None,
            objective: "squared_error".to_string(),
            native_categorical_feature_indices: Vec::new(),
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: None,
            neutralization_metadata: None,
        };
        let valid_artifact = model.to_artifact_bytes().expect("artifact serializes");
        let parsed = deserialize_model_artifact_v1(&valid_artifact).expect("artifact decodes");
        let metadata = parsed.contract.metadata;
        let sections = parsed
            .sections
            .into_iter()
            .map(|section| {
                let mut payload = section.payload;
                if section.descriptor.kind == ModelSectionKind::Trees {
                    payload[20..24].copy_from_slice(&1_u32.to_le_bytes());
                }
                (section.descriptor.kind, payload)
            })
            .collect::<Vec<_>>();
        let artifact = alloygbm_core::serialize_model_artifact_v1(&metadata, &sections)
            .expect("corrupt artifact reserializes");

        let result = Predictor::from_artifact_bytes(&artifact);

        match result {
            Err(PredictorError::ContractViolation(message)) => {
                assert!(
                    message.contains("split feature_index"),
                    "unexpected error message: {message}"
                );
            }
            other => panic!("expected contract violation, got {other:?}"),
        }
    }

    #[test]
    fn predictor_row_rejects_feature_count_mismatch() {
        let (engine_model, _) = train_engine_model();
        let artifact = engine_model
            .to_artifact_bytes()
            .expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("artifact parses");
        let result = predictor.predict_row(&[1.0]);
        assert!(matches!(result, Err(PredictorError::InvalidInput(_))));
    }

    #[test]
    fn batch_rejects_empty_rows() {
        let pred = predictor_stub();
        let result = pred.predict_batch(&[]);
        assert!(matches!(result, Err(PredictorError::InvalidInput(_))));
    }

    #[test]
    fn row_stub_kept_as_alias() {
        let pred = predictor_stub();
        let result = pred.predict_row_stub(&[1.0, 2.0]);
        assert!(matches!(result, Err(PredictorError::InvalidInput(_))));
    }

    #[test]
    fn batch_parallelization_policy_requires_sufficient_workload() {
        assert!(!should_parallel_predict_batch(
            PARALLEL_PREDICT_MIN_ROWS - 1,
            100
        ));
        assert!(!should_parallel_predict_batch(PARALLEL_PREDICT_MIN_ROWS, 1));
        assert!(should_parallel_predict_batch(PARALLEL_PREDICT_MIN_ROWS, 64));
        assert!(should_parallel_predict_batch(4_096, 4));
    }

    // -- Multi-class tests ---------------------------------------------------

    fn multiclass_fixture_dataset() -> TrainingDataset {
        // 9 samples, 2 features, 3 classes (0, 1, 2)
        // Class 0: feature[0] < 1
        // Class 1: feature[0] in [1, 2)
        // Class 2: feature[0] >= 2
        TrainingDataset {
            matrix: DatasetMatrix::new(
                9,
                2,
                vec![
                    0.0, 0.5, //
                    0.3, 0.8, //
                    0.5, 0.2, //
                    1.0, 0.3, //
                    1.3, 0.7, //
                    1.7, 0.4, //
                    2.0, 0.6, //
                    2.5, 0.1, //
                    2.8, 0.9, //
                ],
            )
            .expect("matrix is valid"),
            targets: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            sample_weights: None,
            time_index: None,
            group_id: None,
            factor_exposures: None,
        }
    }

    fn multiclass_fixture_binned_matrix() -> BinnedMatrix {
        BinnedMatrix::new(
            9,
            2,
            9,
            vec![
                0, 2, //
                1, 4, //
                2, 1, //
                3, 1, //
                4, 3, //
                5, 2, //
                6, 3, //
                7, 0, //
                8, 4, //
            ],
        )
        .expect("binned matrix is valid")
    }

    fn train_multiclass_artifact() -> Vec<u8> {
        use alloygbm_engine::{MultiClassSoftmaxObjective, Trainer};

        let dataset = multiclass_fixture_dataset();
        let binned_matrix = multiclass_fixture_binned_matrix();
        let params = fixture_params();
        let trainer = Trainer::new(params).unwrap();
        let backend = CpuBackend;
        let obj = MultiClassSoftmaxObjective::new(3).unwrap();

        let controls = trainer
            .iteration_controls_for_policy(
                &dataset,
                &binned_matrix,
                5,
                alloygbm_engine::TrainingPolicyMode::Manual,
            )
            .unwrap();

        let summary = trainer
            .fit_multiclass_iterations_with_summary(
                &dataset,
                &binned_matrix,
                &backend,
                &obj,
                controls,
            )
            .unwrap();

        summary.model.to_artifact_bytes().unwrap()
    }

    #[test]
    fn test_multiclass_predictor_from_artifact() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        assert!(predictor.is_multiclass());
        assert_eq!(predictor.num_classes(), Some(3));
    }

    #[test]
    fn multiclass_predictor_rejects_metadata_class_count_mismatch() {
        let artifact = train_multiclass_artifact();
        let parsed = deserialize_model_artifact_v1(&artifact).expect("artifact decodes");
        let mut metadata = parsed.contract.metadata;
        metadata.num_classes = Some(4);
        let sections = parsed
            .sections
            .into_iter()
            .map(|section| (section.descriptor.kind, section.payload))
            .collect::<Vec<_>>();
        let malformed = alloygbm_core::serialize_model_artifact_v1(&metadata, &sections)
            .expect("artifact reserializes");

        let err = Predictor::from_artifact_bytes(&malformed)
            .expect_err("metadata/payload class mismatch must fail");
        assert!(err.to_string().contains("num_classes"));
    }

    #[test]
    fn predictor_rejects_objective_section_mismatches() {
        let artifact = train_multiclass_artifact();
        let parsed = deserialize_model_artifact_v1(&artifact).expect("artifact decodes");
        let mut metadata = parsed.contract.metadata;
        metadata.objective = "squared_error".to_string();
        let sections = parsed
            .sections
            .into_iter()
            .map(|section| (section.descriptor.kind, section.payload))
            .collect::<Vec<_>>();
        let malformed = alloygbm_core::serialize_model_artifact_v1(&metadata, &sections)
            .expect("artifact reserializes");
        let error = Predictor::from_artifact_bytes(&malformed)
            .expect_err("MultiClassTrees requires the multiclass objective");
        assert!(error.to_string().contains("multiclass_softmax"));

        let model = same_tree_depth_model(1.0);
        let parsed = deserialize_model_artifact_v1(&model.to_artifact_bytes().unwrap()).unwrap();
        let mut metadata = parsed.contract.metadata;
        metadata.objective = "multiclass_softmax".to_string();
        metadata.num_classes = Some(2);
        let sections = parsed
            .sections
            .into_iter()
            .map(|section| (section.descriptor.kind, section.payload))
            .collect::<Vec<_>>();
        let malformed = alloygbm_core::serialize_model_artifact_v1(&metadata, &sections).unwrap();
        let error = Predictor::from_artifact_bytes(&malformed)
            .expect_err("Trees cannot carry multiclass metadata");
        assert!(error.to_string().contains("multiclass"));
    }

    #[test]
    fn multiclass_dart_artifact_predictor_raw_scores_match_weighted_training_state() {
        let dataset = multiclass_fixture_dataset();
        let binned_matrix = multiclass_fixture_binned_matrix();
        let params = TrainParams {
            max_depth: 1,
            min_data_in_leaf: 1,
            lambda_l2: 0.0,
            seed: 29,
            deterministic: true,
            boosting_mode: BoostingMode::Dart {
                drop_rate: 0.85,
                max_drop: 4,
                normalize_type: DartNormalize::Tree,
                sample_type: DartSampleType::Uniform,
                skip_drop: 0.0,
            },
            ..TrainParams::default()
        };
        let controls =
            alloygbm_engine::IterationControls::new(6, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
        let summary = alloygbm_engine::Trainer::new(params)
            .unwrap()
            .fit_multiclass_iterations_with_summary(
                &dataset,
                &binned_matrix,
                &CpuBackend,
                &alloygbm_engine::MultiClassSoftmaxObjective::new(3).unwrap(),
                controls,
            )
            .unwrap();
        assert!(
            summary
                .model
                .class_stumps
                .iter()
                .flatten()
                .any(|stump| (stump.tree_weight - 1.0).abs() > f32::EPSILON)
        );

        let rows = (0..binned_matrix.row_count)
            .map(|row| {
                (0..binned_matrix.feature_count)
                    .map(|feature| {
                        binned_matrix.row_bin(row * binned_matrix.feature_count + feature) as f32
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut training_raw = summary
            .model
            .baseline_predictions
            .iter()
            .map(|&baseline| vec![baseline; rows.len()])
            .collect::<Vec<_>>();
        for (class_k, stumps) in summary.model.class_stumps.iter().enumerate() {
            for stump in stumps {
                const TREE_NODE_STRIDE: u32 = 1 << 20;
                assert_eq!(
                    stump.split.node_id % TREE_NODE_STRIDE,
                    0,
                    "max_depth=1 fixture must produce root-only class trees"
                );
                for (row_index, row) in rows.iter().enumerate() {
                    let bin = row[stump.split.feature_index as usize] as u16;
                    let leaf = if bin <= stump.split.threshold_bin {
                        stump.left_leaf_value.as_scalar()
                    } else {
                        stump.right_leaf_value.as_scalar()
                    };
                    training_raw[class_k][row_index] += stump.tree_weight * leaf;
                }
            }
        }

        let bytes = summary.model.to_artifact_bytes().unwrap();
        let predictor = Predictor::from_artifact_bytes(&bytes).unwrap();
        let baselines = predictor.baseline_predictions.as_ref().unwrap();
        let class_trees = predictor.class_trees.as_ref().unwrap();
        let mut artifact_raw = baselines
            .iter()
            .map(|&baseline| vec![baseline; rows.len()])
            .collect::<Vec<_>>();
        for (row_index, row) in rows.iter().enumerate() {
            for (class_k, trees) in class_trees.iter().enumerate() {
                for tree in trees {
                    artifact_raw[class_k][row_index] +=
                        predict_tree_contribution(tree, row, predictor.use_float_thresholds);
                }
            }
        }

        for (class_k, (actual_rows, expected_rows)) in
            artifact_raw.iter().zip(&training_raw).enumerate()
        {
            for (row, (&actual, &expected)) in actual_rows.iter().zip(expected_rows).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1.0e-6,
                    "class {class_k}, row {row}: artifact raw score {actual} != weighted training state {expected}"
                );
            }
        }
    }

    #[test]
    fn test_multiclass_predict_batch_shape() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        let rows = vec![vec![0.2, 0.5], vec![1.5, 0.3], vec![2.7, 0.8]];
        let result = predictor.predict_batch_multiclass(&rows).unwrap();
        // 3 rows * 3 classes = 9 values
        assert_eq!(result.len(), 9);
    }

    #[test]
    fn test_multiclass_predict_softmax_sums_to_one() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        let rows = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.5],
            vec![2.0, 1.0],
            vec![0.5, 0.3],
            vec![1.5, 0.7],
        ];
        let result = predictor.predict_batch_multiclass(&rows).unwrap();
        assert_eq!(result.len(), 15); // 5 * 3

        for row_idx in 0..5 {
            let start = row_idx * 3;
            let row_sum: f32 = result[start..start + 3].iter().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-5,
                "row {row_idx} probabilities sum to {row_sum}, expected 1.0"
            );
            // All probabilities should be in [0, 1]
            for &p in &result[start..start + 3] {
                assert!(
                    (0.0..=1.0).contains(&p),
                    "probability {p} out of [0,1] range"
                );
            }
        }
    }

    #[test]
    fn test_multiclass_predict_dense_matches_batch() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        let rows = vec![vec![0.2, 0.5], vec![1.5, 0.3], vec![2.7, 0.8]];
        let batch_result = predictor.predict_batch_multiclass(&rows).unwrap();
        let dense_values: Vec<f32> = rows.iter().flatten().copied().collect();
        let dense_result = predictor
            .predict_batch_dense_multiclass(&dense_values, 3, 2)
            .unwrap();
        assert_eq!(batch_result.len(), dense_result.len());
        for (a, b) in batch_result.iter().zip(dense_result.iter()) {
            assert!((a - b).abs() < 1e-6, "batch {a} != dense {b}");
        }
    }

    #[test]
    fn test_multiclass_predict_row_errors_on_multiclass() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        let result = predictor.predict_row(&[0.5, 0.3]);
        assert!(result.is_err());
        if let Err(PredictorError::ContractViolation(msg)) = result {
            assert!(
                msg.contains("multiclass") || msg.contains("multi-class"),
                "unexpected error: {msg}"
            );
        } else {
            panic!(
                "expected ContractViolation error for predict_row on multiclass, got {:?}",
                result
            );
        }
    }

    #[test]
    fn test_multiclass_predict_batch_errors_on_multiclass() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();
        let result = predictor.predict_batch(&[vec![0.5, 0.3]]);
        assert!(result.is_err());
    }

    /// Build an artifact with one categorical split (feature 0: cats 0,1 left → leaf -0.1,
    /// cats 2,3 right → leaf 0.1) and baseline 0.5.
    fn build_categorical_artifact() -> Vec<u8> {
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.5,
            feature_count: 2,
            stumps: vec![TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 0,
                    threshold_bin: 0,
                    gain: 2.0,
                    default_left: true,
                    is_categorical: true,
                    categorical_bitset: Some(vec![0b0000_0011]), // cats 0,1 go left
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
            }],
            categorical_state: None,
            node_debug_stats: None,
            objective: "squared_error".to_string(),
            native_categorical_feature_indices: vec![0],
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: None,
            neutralization_metadata: None,
        };
        model.to_artifact_bytes().expect("serialize should succeed")
    }

    #[test]
    fn test_predict_categorical_split() {
        let artifact = build_categorical_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();

        // Category 0 → left → baseline + left_leaf_value = 0.5 + (-0.1) = 0.4
        let pred0 = predictor.predict_row(&[0.0, 99.0]).unwrap();
        assert!(
            (pred0 - 0.4).abs() < 1e-6,
            "cat 0 should go left: got {pred0}"
        );

        // Category 1 → left → 0.4
        let pred1 = predictor.predict_row(&[1.0, 99.0]).unwrap();
        assert!(
            (pred1 - 0.4).abs() < 1e-6,
            "cat 1 should go left: got {pred1}"
        );

        // Category 2 → right → baseline + right_leaf_value = 0.5 + 0.1 = 0.6
        let pred2 = predictor.predict_row(&[2.0, 99.0]).unwrap();
        assert!(
            (pred2 - 0.6).abs() < 1e-6,
            "cat 2 should go right: got {pred2}"
        );

        // Category 3 → right → 0.6
        let pred3 = predictor.predict_row(&[3.0, 99.0]).unwrap();
        assert!(
            (pred3 - 0.6).abs() < 1e-6,
            "cat 3 should go right: got {pred3}"
        );

        // NaN → default_left (true) → 0.4
        let pred_nan = predictor.predict_row(&[f32::NAN, 99.0]).unwrap();
        assert!(
            (pred_nan - 0.4).abs() < 1e-6,
            "NaN should go default_left: got {pred_nan}"
        );
    }

    #[test]
    fn test_predict_categorical_and_continuous_mixed() {
        // Build an artifact with one categorical stump (feature 0) and one continuous stump (feature 1).
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.0,
            feature_count: 2,
            stumps: vec![
                // Categorical split on feature 0: cats 0,1 left (-0.2), cats 2+ right (+0.2)
                TrainedStump {
                    split: SplitCandidate {
                        node_id: 0,
                        feature_index: 0,
                        threshold_bin: 0,
                        gain: 2.0,
                        default_left: true,
                        is_categorical: true,
                        categorical_bitset: Some(vec![0b0000_0011]),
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
                    left_leaf_value: LeafValue::Scalar(-0.2),
                    right_leaf_value: LeafValue::Scalar(0.2),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
                // Continuous split on feature 1: threshold_bin 3 (i.e. <=3 left, >3 right)
                // node_id in tree 1 (tree_id=1, local=0 → 1 * 1048576 + 0)
                TrainedStump {
                    split: SplitCandidate {
                        node_id: 1_048_576,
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
                    left_leaf_value: LeafValue::Scalar(0.1),
                    right_leaf_value: LeafValue::Scalar(-0.1),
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
        let artifact = model.to_artifact_bytes().expect("serialize should succeed");
        let predictor = Predictor::from_artifact_bytes(&artifact).unwrap();

        // Cat 0 (left, -0.2) + continuous 2.0 (<=3, left, +0.1) = -0.1
        let p1 = predictor.predict_row(&[0.0, 2.0]).unwrap();
        assert!((p1 - (-0.1)).abs() < 1e-6, "cat0+cont_left: got {p1}");

        // Cat 0 (left, -0.2) + continuous 5.0 (>3, right, -0.1) = -0.3
        let p2 = predictor.predict_row(&[0.0, 5.0]).unwrap();
        assert!((p2 - (-0.3)).abs() < 1e-6, "cat0+cont_right: got {p2}");

        // Cat 2 (right, +0.2) + continuous 2.0 (left, +0.1) = 0.3
        let p3 = predictor.predict_row(&[2.0, 2.0]).unwrap();
        assert!((p3 - 0.3).abs() < 1e-6, "cat2+cont_left: got {p3}");

        // Cat 2 (right, +0.2) + continuous 5.0 (right, -0.1) = 0.1
        let p4 = predictor.predict_row(&[2.0, 5.0]).unwrap();
        assert!((p4 - 0.1).abs() < 1e-6, "cat2+cont_right: got {p4}");

        // Verify batch prediction matches individual predictions
        let batch = predictor
            .predict_batch(&[
                vec![0.0, 2.0],
                vec![0.0, 5.0],
                vec![2.0, 2.0],
                vec![2.0, 5.0],
            ])
            .unwrap();
        assert!((batch[0] - p1).abs() < 1e-6);
        assert!((batch[1] - p2).abs() < 1e-6);
        assert!((batch[2] - p3).abs() < 1e-6);
        assert!((batch[3] - p4).abs() < 1e-6);
    }

    #[test]
    fn pl_tree_artifact_roundtrip_train_predict_via_predictor() {
        // Train a 2-feature model with leaf_model=Linear, save, reload via Predictor,
        // and verify predictions are bit-for-bit identical.
        let n = 16_usize;
        let fc = 2_usize;
        let float_values: Vec<f32> = (0..n)
            .flat_map(|i| {
                let x0 = i as f32 / (n as f32 - 1.0);
                let x1 = 1.0 - x0;
                [x0, x1]
            })
            .collect();
        let targets: Vec<f32> = (0..n)
            .map(|i| float_values[i * fc] * 1.5 - float_values[i * fc + 1] * 0.8)
            .collect();

        let dataset = TrainingDataset {
            matrix: DatasetMatrix::new(n, fc, float_values.clone()).expect("matrix ok"),
            targets: targets.clone(),
            sample_weights: None,
            time_index: None,
            group_id: None,
            factor_exposures: None,
        };

        // Build a 4-bin binned matrix.
        let bins: Vec<u8> = (0..n)
            .flat_map(|i| {
                let b0 = (i * 4 / n) as u8;
                let b1 = 3_u8.saturating_sub(b0);
                [b0, b1]
            })
            .collect();
        let binned = BinnedMatrix::new(n, fc, 4, bins).expect("binned ok");

        let params = TrainParams {
            leaf_model: LeafModelKind::Linear,
            ..Default::default()
        };

        let trainer = Trainer::new(params).expect("params valid");
        let engine_model = trainer
            .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 4)
            .expect("training succeeds");

        // Save via engine, reload via Predictor.
        let bytes = engine_model.to_artifact_bytes().expect("serializes");
        let predictor = Predictor::from_artifact_bytes(&bytes).expect("Predictor loads");

        // Verify LinearLeafCoefficients section is present.
        let parsed = deserialize_model_artifact_v1(&bytes).expect("parses");
        assert!(
            parsed
                .sections
                .iter()
                .any(|s| s.descriptor.kind == ModelSectionKind::LinearLeafCoefficients),
            "LinearLeafCoefficients section missing"
        );

        // Predictions must match between engine model and Predictor.
        let test_rows = [[0.0f32, 1.0], [0.333, 0.667], [0.667, 0.333], [1.0, 0.0]];
        for row in &test_rows {
            let engine_pred = engine_model
                .predict_batch(&[row.to_vec()])
                .expect("engine predicts")[0];
            let pred_pred = predictor.predict_row(row).expect("predictor predicts");
            assert!(
                (engine_pred - pred_pred).abs() < 1e-4,
                "mismatch for row {:?}: engine={engine_pred} predictor={pred_pred}",
                row
            );
        }
    }

    #[test]
    fn pl_tree_predictor_uses_scaled_linear_leaf_metadata_after_artifact_roundtrip() {
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.1,
            feature_count: 2,
            stumps: vec![TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 0,
                    threshold_bin: 1,
                    gain: 1.0,
                    default_left: true,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 4,
                    },
                    right_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 4,
                    },
                },
                left_leaf_value: LeafValue::Linear(LinearLeaf::scaled(
                    1.0,
                    vec![2.0],
                    vec![1],
                    vec![10.0],
                    vec![0.5],
                )),
                right_leaf_value: LeafValue::Linear(LinearLeaf::scaled(
                    -0.5,
                    vec![-1.5],
                    vec![1],
                    vec![4.0],
                    vec![2.0],
                )),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            }],
            categorical_state: None,
            node_debug_stats: None,
            objective: "squared_error".to_string(),
            native_categorical_feature_indices: Vec::new(),
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: Some(vec![0.0, 12.0]),
            neutralization_metadata: None,
        };

        let artifact = model.to_artifact_bytes().expect("artifact serializes");
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("predictor loads");

        let left_row = [0.0_f32, 14.0_f32];
        let left_pred = predictor.predict_row(&left_row).expect("left prediction");
        assert!(
            (left_pred - 5.1).abs() < 1e-6,
            "left prediction: {left_pred}"
        );

        let left_nan = predictor
            .predict_row(&[0.0_f32, f32::NAN])
            .expect("left NaN prediction");
        assert!(
            (left_nan - 1.1).abs() < 1e-6,
            "left NaN prediction: {left_nan}"
        );

        let right_row = [3.0_f32, 3.5_f32];
        let right_pred = predictor.predict_row(&right_row).expect("right prediction");
        assert!(
            (right_pred - 1.1).abs() < 1e-6,
            "right prediction: {right_pred}"
        );
    }

    fn build_20_tree_dart_artifact(objective: &str) -> Vec<u8> {
        let mut stumps = Vec::new();
        for t in 0..20_u32 {
            let base_id = t * TREE_NODE_STRIDE;
            stumps.push(TrainedStump {
                split: scalar_split(base_id, t % 3, (t % 7) as u16),
                left_leaf_value: LeafValue::Scalar(-0.05 * (t as f32 + 1.0)),
                right_leaf_value: LeafValue::Scalar(0.04 * (t as f32 + 1.0)),
                tree_weight: if t % 3 == 0 { 0.75 } else { 1.25 },
                multi_output_leaf_values: None,
            });
            stumps.push(TrainedStump {
                split: SplitCandidate {
                    node_id: base_id + 1,
                    feature_index: (t + 1) % 3,
                    threshold_bin: (t % 5) as u16,
                    gain: 0.5,
                    default_left: t % 2 == 0,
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
                left_leaf_value: LeafValue::Scalar(0.01 * t as f32),
                right_leaf_value: LeafValue::Scalar(-0.02 * t as f32),
                tree_weight: if t % 3 == 0 { 0.75 } else { 1.25 },
                multi_output_leaf_values: None,
            });
        }
        let model = TrainedModel {
            requires_init_score: false,
            baseline_prediction: 0.25,
            feature_count: 3,
            stumps,
            categorical_state: None,
            node_debug_stats: None,
            objective: objective.to_string(),
            native_categorical_feature_indices: Vec::new(),
            morph_metadata: None,
            dro_metadata: None,
            feature_baseline: None,
            neutralization_metadata: None,
        };
        model.to_artifact_bytes().expect("artifact serializes")
    }

    #[test]
    fn quickscorer_predictor_dart_and_threshold_conversions_are_bit_exact() {
        let rows: Vec<f32> = (0..130)
            .flat_map(|r| {
                let f0 = if r % 17 == 0 {
                    f32::NAN
                } else if r % 19 == 0 {
                    -0.0
                } else if r % 23 == 0 {
                    f32::INFINITY
                } else {
                    (r as f32 * 0.13) - 4.0
                };
                let f1 = if r % 11 == 0 {
                    f32::NAN
                } else if r % 29 == 0 {
                    f32::NEG_INFINITY
                } else {
                    (r % 9) as f32
                };
                let f2 = (r % 13) as f32 * 0.5 - 2.0;
                [f0, f1, f2]
            })
            .collect();
        let row_count = 130;
        let feature_count = 3;
        let row_vecs: Vec<Vec<f32>> = rows.chunks(feature_count).map(<[f32]>::to_vec).collect();

        for objective in ["squared_error", "binary_crossentropy", "poisson"] {
            let artifact = build_20_tree_dart_artifact(objective);
            for mode in 0..4 {
                let mut predictor = Predictor::from_artifact_bytes(&artifact).expect("loads");
                assert!(predictor.quickscorer.get().is_none());
                assert!(predictor.get_or_init_quickscorer().is_some());
                match mode {
                    0 => {}
                    1 => predictor
                        .convert_bin_thresholds_to_float(&[-5.0, 0.0, -2.0], &[12.0, 8.0, 4.0], 254)
                        .expect("linear convert"),
                    2 => predictor
                        .convert_bin_thresholds_to_float_quantile(&[
                            vec![-2.0, -0.5, 0.0, 1.5, 3.0, 5.0],
                            vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                            vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                        ])
                        .expect("quantile convert"),
                    _ => predictor
                        .convert_bin_thresholds_to_float_prebinned()
                        .expect("prebinned convert"),
                }
                if mode != 0 {
                    assert!(predictor.quickscorer.get().is_none());
                }
                assert!(predictor.get_or_init_quickscorer().is_some());

                let expected: Vec<f32> = row_vecs
                    .iter()
                    .map(|row| predictor.predict_row(row).expect("row predicts"))
                    .collect();
                let dense = predictor
                    .predict_batch_dense(&rows, row_count, feature_count)
                    .expect("dense predicts");
                let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let from_bytes = predictor
                    .predict_batch_dense_bytes(&bytes, row_count, feature_count)
                    .expect("bytes predicts");
                let batch = predictor.predict_batch(&row_vecs).expect("batch predicts");

                for i in 0..row_count {
                    assert_eq!(
                        dense[i].to_bits(),
                        expected[i].to_bits(),
                        "obj={objective} mode={mode} dense row {i}"
                    );
                    assert_eq!(
                        from_bytes[i].to_bits(),
                        expected[i].to_bits(),
                        "obj={objective} mode={mode} bytes row {i}"
                    );
                    assert_eq!(
                        batch[i].to_bits(),
                        expected[i].to_bits(),
                        "obj={objective} mode={mode} batch row {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn quickscorer_skips_categorical_and_linear_artifacts() {
        let cat = Predictor::from_artifact_bytes(&build_categorical_artifact()).unwrap();
        assert!(cat.get_or_init_quickscorer().is_none());

        let lin = Predictor::from_artifact_bytes(
            &TrainedModel {
                requires_init_score: false,
                baseline_prediction: 0.0,
                feature_count: 2,
                stumps: (0..20)
                    .map(|t| TrainedStump {
                        split: scalar_split(t * TREE_NODE_STRIDE, 0, 1),
                        left_leaf_value: LeafValue::Linear(LinearLeaf::scaled(
                            0.1,
                            vec![1.0],
                            vec![1],
                            vec![0.0],
                            vec![1.0],
                        )),
                        right_leaf_value: LeafValue::Scalar(0.2),
                        tree_weight: 1.0,
                        multi_output_leaf_values: None,
                    })
                    .collect(),
                categorical_state: None,
                node_debug_stats: None,
                objective: "squared_error".to_string(),
                native_categorical_feature_indices: Vec::new(),
                morph_metadata: None,
                dro_metadata: None,
                feature_baseline: None,
                neutralization_metadata: None,
            }
            .to_artifact_bytes()
            .unwrap(),
        )
        .unwrap();
        assert!(lin.get_or_init_quickscorer().is_none());
    }

    fn train_eligible_multiclass_artifact(rounds: usize) -> Vec<u8> {
        use alloygbm_engine::{MultiClassSoftmaxObjective, Trainer};

        let dataset = multiclass_fixture_dataset();
        let binned_matrix = multiclass_fixture_binned_matrix();
        let mut params = fixture_params();
        params.max_depth = 2;
        let trainer = Trainer::new(params).unwrap();
        let backend = CpuBackend;
        let obj = MultiClassSoftmaxObjective::new(3).unwrap();
        let controls = trainer
            .iteration_controls_for_policy(
                &dataset,
                &binned_matrix,
                rounds,
                alloygbm_engine::TrainingPolicyMode::Manual,
            )
            .unwrap();
        trainer
            .fit_multiclass_iterations_with_summary(
                &dataset,
                &binned_matrix,
                &backend,
                &obj,
                controls,
            )
            .unwrap()
            .model
            .to_artifact_bytes()
            .unwrap()
    }

    #[test]
    fn quickscorer_predictor_partial_eq_single_and_multiclass() {
        let single_artifact = build_20_tree_dart_artifact("squared_error");
        for mode in 0..4 {
            let mut p = Predictor::from_artifact_bytes(&single_artifact).expect("single loads");
            match mode {
                0 => {}
                1 => p
                    .convert_bin_thresholds_to_float(&[-5.0, 0.0, -2.0], &[12.0, 8.0, 4.0], 254)
                    .expect("linear convert"),
                2 => p
                    .convert_bin_thresholds_to_float_quantile(&[
                        vec![-2.0, -0.5, 0.0, 1.5, 3.0, 5.0],
                        vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                        vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                    ])
                    .expect("quantile convert"),
                _ => p
                    .convert_bin_thresholds_to_float_prebinned()
                    .expect("prebinned convert"),
            }
            assert!(
                p.get_or_init_quickscorer().is_some(),
                "single mode {mode} eligible"
            );
            assert_eq!(p, p, "single mode {mode} self equality");
            assert_eq!(p.clone(), p, "single mode {mode} clone equality");
        }

        let mc_artifact = train_eligible_multiclass_artifact(20);
        let mc_rows: Vec<f32> = (0..40)
            .flat_map(|r| {
                let f0 = if r % 9 == 0 {
                    f32::NAN
                } else if r % 13 == 0 {
                    -0.0
                } else if r % 17 == 0 {
                    f32::INFINITY
                } else {
                    (r % 10) as f32 * 0.5 - 1.0
                };
                let f1 = if r % 7 == 0 {
                    f32::NAN
                } else if r % 11 == 0 {
                    f32::NEG_INFINITY
                } else {
                    (r % 6) as f32
                };
                [f0, f1]
            })
            .collect();
        let mc_row_vecs: Vec<Vec<f32>> = mc_rows.chunks(2).map(<[f32]>::to_vec).collect();

        for mode in 0..4 {
            let mut mc = Predictor::from_artifact_bytes(&mc_artifact).expect("multiclass loads");
            match mode {
                0 => {}
                1 => mc
                    .convert_bin_thresholds_to_float(&[-2.0, 0.0], &[6.0, 6.0], 254)
                    .expect("mc linear convert"),
                2 => mc
                    .convert_bin_thresholds_to_float_quantile(&[
                        vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                        vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                    ])
                    .expect("mc quantile convert"),
                _ => mc
                    .convert_bin_thresholds_to_float_prebinned()
                    .expect("mc prebinned convert"),
            }
            assert!(
                mc.class_quickscorers.get().is_none(),
                "multiclass mode {mode} lazy before first batch"
            );
            assert!(
                mc.get_or_init_class_quickscorers().is_some(),
                "multiclass mode {mode} eligible"
            );
            assert_eq!(mc, mc, "multiclass mode {mode} self equality");
            assert_eq!(mc.clone(), mc, "multiclass mode {mode} clone equality");

            let expected = mc
                .predict_batch_multiclass(&mc_row_vecs)
                .expect("mc batch fallback");
            let actual = mc
                .predict_batch_dense_multiclass(&mc_rows, mc_row_vecs.len(), 2)
                .expect("mc dense quickscorer");
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "multiclass mode {mode} idx {i}: actual={a} != expected={e}"
                );
            }
        }
    }

    #[test]
    fn quickscorer_multiclass_mixed_eligibility_handles_hybrid_and_short_class() {
        let make_tree = |categorical: bool| CompactPredictorTree {
            nodes: vec![CompactPredictorNode {
                feature_index: 0,
                threshold_bin: 1.0,
                left_child: NO_COMPACT_INDEX,
                right_child: NO_COMPACT_INDEX,
                left_leaf_value: -0.1,
                right_leaf_value: 0.1,
                categorical_index: NO_COMPACT_INDEX,
                left_linear_index: NO_COMPACT_INDEX,
                right_linear_index: NO_COMPACT_INDEX,
                flags: if categorical {
                    NODE_FLAG_CATEGORICAL
                } else {
                    0
                },
            }],
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: 0,
            tree_weight: 1.0,
        };

        let eligible_class: Vec<CompactPredictorTree> = (0..20).map(|_| make_tree(false)).collect();
        let short_class: Vec<CompactPredictorTree> = (0..15).map(|_| make_tree(false)).collect();
        assert!(
            build_class_quickscorers(&[eligible_class.clone(), short_class], 2, false).is_none()
        );

        let mut cat_class = eligible_class.clone();
        cat_class[0] = make_tree(true);
        let hybrid = build_class_quickscorers(&[eligible_class, cat_class], 2, false)
            .expect("19 eligible + 1 categorical should compile hybrid QuickScorer");
        assert!(hybrid[0].fallback_tree_indices.is_empty());
        assert_eq!(hybrid[1].fallback_tree_indices, vec![0]);
    }

    fn make_full_numeric_tree(depth: usize, feature_count: usize, seed: u64) -> PredictorTree {
        let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        fn build(
            d: usize,
            max_d: usize,
            fc: usize,
            next: &mut impl FnMut() -> u64,
            nodes: &mut Vec<CompactPredictorNode>,
        ) -> u32 {
            let idx = nodes.len() as u32;
            nodes.push(CompactPredictorNode {
                feature_index: 0,
                threshold_bin: 0.0,
                left_child: NO_COMPACT_INDEX,
                right_child: NO_COMPACT_INDEX,
                left_leaf_value: 0.0,
                right_leaf_value: 0.0,
                categorical_index: NO_COMPACT_INDEX,
                left_linear_index: NO_COMPACT_INDEX,
                right_linear_index: NO_COMPACT_INDEX,
                flags: 0,
            });
            let fi = (next() as usize % fc) as u32;
            let thr = ((next() % 11) as f32) * 0.5 - 2.0;
            let default_left = (next() & 1) != 0;
            let (lc, ll) = if d + 1 < max_d {
                (build(d + 1, max_d, fc, next, nodes), 0.0)
            } else {
                (NO_COMPACT_INDEX, ((next() % 101) as f32 - 50.0) * 0.011)
            };
            let (rc, rl) = if d + 1 < max_d {
                (build(d + 1, max_d, fc, next, nodes), 0.0)
            } else {
                (NO_COMPACT_INDEX, ((next() % 101) as f32 - 50.0) * 0.013)
            };
            nodes[idx as usize] = CompactPredictorNode {
                feature_index: fi,
                threshold_bin: thr,
                left_child: lc,
                right_child: rc,
                left_leaf_value: ll,
                right_leaf_value: rl,
                categorical_index: NO_COMPACT_INDEX,
                left_linear_index: NO_COMPACT_INDEX,
                right_linear_index: NO_COMPACT_INDEX,
                flags: if default_left {
                    NODE_FLAG_DEFAULT_LEFT
                } else {
                    0
                },
            };
            idx
        }
        let mut nodes = Vec::new();
        let root = build(0, depth, feature_count, &mut next, &mut nodes);
        CompactPredictorTree {
            nodes,
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: root,
            tree_weight: 1.0,
        }
    }

    fn make_categorical_tree(feature_index: u32, bitset: Vec<u8>) -> PredictorTree {
        CompactPredictorTree {
            nodes: vec![CompactPredictorNode {
                feature_index,
                threshold_bin: 0.0,
                left_child: NO_COMPACT_INDEX,
                right_child: NO_COMPACT_INDEX,
                left_leaf_value: -0.23,
                right_leaf_value: 0.31,
                categorical_index: 0,
                left_linear_index: NO_COMPACT_INDEX,
                right_linear_index: NO_COMPACT_INDEX,
                flags: NODE_FLAG_CATEGORICAL | NODE_FLAG_DEFAULT_LEFT,
            }],
            categorical_bitsets: vec![bitset],
            linear_leaves: Vec::new(),
            root_index: 0,
            tree_weight: 1.0,
        }
    }

    #[test]
    fn hybrid_quickscorer_single_output_and_multiclass_match_compact_walker() {
        let fc = 4;
        let build_mixed = |seed_base: u64| -> Vec<PredictorTree> {
            let mut trees: Vec<PredictorTree> = (0..20)
                .map(|i| {
                    let mut t = make_full_numeric_tree(3, fc, seed_base + i);
                    t.tree_weight = if i % 4 == 0 { 0.65 } else { 1.0 };
                    collapse_tree_branch_contributions(&mut t);
                    t
                })
                .collect();
            let mut cat1 = make_categorical_tree(0, vec![0b0000_0101]);
            cat1.tree_weight = 0.8;
            collapse_tree_branch_contributions(&mut cat1);
            let mut deep = make_full_numeric_tree(7, fc, seed_base + 500);
            deep.tree_weight = 0.55;
            collapse_tree_branch_contributions(&mut deep);
            let mut cat2 = make_categorical_tree(2, vec![0b0000_0010]);
            cat2.tree_weight = 1.25;
            collapse_tree_branch_contributions(&mut cat2);
            trees.insert(3, cat1);
            trees.insert(12, deep);
            trees.push(cat2);
            trees
        };

        let row_count = 32;
        let data: Vec<f32> = (0..row_count)
            .flat_map(|r| {
                [
                    if r % 9 == 0 {
                        f32::NAN
                    } else {
                        (r % 5) as f32 - 1.0
                    },
                    (r % 7) as f32 * 0.5 - 1.5,
                    if r % 11 == 0 {
                        f32::NAN
                    } else {
                        (r % 4) as f32
                    },
                    (r % 6) as f32 - 2.0,
                ]
            })
            .collect();
        let row_vecs: Vec<Vec<f32>> = data.chunks(fc).map(<[f32]>::to_vec).collect();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();

        for objective in ["squared_error", "binary_crossentropy", "poisson"] {
            let metadata = ModelMetadata {
                requires_init_score: false,
                format_version: MODEL_FORMAT_V1,
                feature_names: (0..fc).map(|i| format!("f{i}")).collect(),
                trained_device: Device::Cpu,
                objective: objective.to_string(),
                num_classes: None,
            };
            let mut p = Predictor::new(metadata);
            p.baseline_prediction = 0.15;
            p.trees = build_mixed(10);
            p.use_float_thresholds = true;
            p.reset_quickscorers();

            let hqs = p
                .get_or_init_quickscorer()
                .expect("mixed model must build HybridQuickScorer");
            assert_eq!(hqs.qs.num_trees(), 20);
            assert_eq!(hqs.fallback_tree_indices, vec![3, 12, 22]);

            let expected: Vec<f32> = row_vecs
                .iter()
                .map(|row| p.predict_row(row).unwrap())
                .collect();
            let actual_rows = p.predict_batch(&row_vecs).unwrap();
            let actual_dense = p.predict_batch_dense(&data, row_count, fc).unwrap();
            let actual_bytes = p.predict_batch_dense_bytes(&bytes, row_count, fc).unwrap();

            assert_eq!(actual_rows, expected, "row batch: {objective}");
            assert_eq!(actual_dense, expected, "dense batch: {objective}");
            assert_eq!(actual_bytes, expected, "byte batch: {objective}");
        }

        // Multiclass hybrid parity
        let k = 3;
        let mc_meta = ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: (0..fc).map(|i| format!("f{i}")).collect(),
            trained_device: Device::Cpu,
            objective: "multiclass_softmax".to_string(),
            num_classes: Some(k as u32),
        };
        let mut mc = Predictor::new(mc_meta);
        mc.num_classes = Some(k);
        mc.baseline_predictions = Some(vec![0.1, -0.2, 0.3]);
        mc.class_trees = Some((0..k).map(|c| build_mixed(100 + c as u64 * 50)).collect());
        mc.use_float_thresholds = true;
        mc.reset_quickscorers();

        let class_qs = mc
            .get_or_init_class_quickscorers()
            .expect("mixed multiclass model must build hybrid QuickScorers");
        for hqs in class_qs {
            assert_eq!(hqs.qs.num_trees(), 20);
            assert_eq!(hqs.fallback_tree_indices, vec![3, 12, 22]);
        }

        let expected_mc = mc.predict_batch_multiclass(&row_vecs).unwrap();
        let actual_mc = mc
            .predict_batch_dense_multiclass(&data, row_count, fc)
            .unwrap();
        assert_eq!(actual_mc.len(), expected_mc.len());
        assert_eq!(actual_mc, expected_mc);
    }

    #[test]
    fn collapsed_pl_tree_merges_duplicate_features_and_preserves_predictions() {
        // Depth-4 spine (4 internal nodes) where every ancestor and terminal leaf
        // uses overlapping features [0, 1] with distinct (mean, inv_std).
        let make_ll = |depth: usize| LinearLeafCompact {
            intercept: 0.1 * (depth as f32 + 1.0),
            weights: vec![0.25 + 0.05 * depth as f32, -0.15 - 0.03 * depth as f32],
            feature_indices: vec![0, 1],
            feature_means: vec![0.2 * depth as f32, -0.1 * depth as f32],
            feature_inv_stds: vec![1.0 + 0.25 * depth as f32, 0.8 + 0.2 * depth as f32],
        };

        let raw_leaves: Vec<LinearLeafCompact> = (0..5).map(make_ll).collect();
        let mut nodes = Vec::new();
        for d in 0..4 {
            nodes.push(CompactPredictorNode {
                feature_index: (d % 2) as u32,
                threshold_bin: d as f32 + 0.5,
                left_child: if d < 3 {
                    (d + 1) as u32
                } else {
                    NO_COMPACT_INDEX
                },
                right_child: NO_COMPACT_INDEX,
                left_leaf_value: 0.0,
                right_leaf_value: 0.05 * d as f32,
                categorical_index: NO_COMPACT_INDEX,
                left_linear_index: d as u32,
                right_linear_index: if d == 3 { 4 } else { NO_COMPACT_INDEX },
                flags: NODE_FLAG_DEFAULT_LEFT,
            });
        }
        let tree_weight = 0.7_f32;
        let mut tree = CompactPredictorTree {
            nodes,
            categorical_bitsets: Vec::new(),
            linear_leaves: raw_leaves.clone(),
            root_index: 0,
            tree_weight,
        };

        // Compute uncollapsed reference sum along every possible path.
        let uncollapsed_eval = |row: &[f32]| -> f32 {
            let mut sum = 0.0_f32;
            for d in 0..4 {
                let go_left = if row[d % 2].is_nan() {
                    true
                } else {
                    row[d % 2] < d as f32 + 0.5
                };
                if go_left {
                    sum += tree_weight * raw_leaves[d].eval(row);
                } else {
                    sum += if d == 3 {
                        tree_weight * raw_leaves[4].eval(row)
                    } else {
                        tree_weight * (0.05 * d as f32)
                    };
                    break;
                }
            }
            sum
        };

        collapse_tree_branch_contributions(&mut tree);

        // Uncollapsed depth-4 left terminal leaf would have 4 * 2 = 8 terms;
        // merged leaf has at most 2 unique feature terms.
        let terminal_left = tree.linear_leaf(tree.nodes[3].left_linear_index).unwrap();
        assert_eq!(terminal_left.feature_indices.len(), 2);
        assert!(terminal_left.feature_indices.len() < 8);
        let terminal_right = tree.linear_leaf(tree.nodes[3].right_linear_index).unwrap();
        assert_eq!(terminal_right.feature_indices.len(), 2);

        let test_rows = [
            [0.0_f32, 0.0],
            [0.1, 0.2],
            [1.0, 2.0],
            [0.2, 3.0],
            [0.1, 1.0],
            [f32::NAN, 0.5],
            [0.1, f32::NAN],
            [f32::NAN, f32::NAN],
        ];
        for row in &test_rows {
            let expected = uncollapsed_eval(row);
            let actual = predict_tree_contribution(&tree, row, true);
            assert!(
                (actual - expected).abs() < 1e-5,
                "row={row:?}: actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn multiclass_rejects_raw_single_output_prediction_methods() {
        let artifact = train_multiclass_artifact();
        let predictor = Predictor::from_artifact_bytes(&artifact).expect("load multiclass");
        assert!(predictor.is_multiclass());
        let row = vec![0.0; predictor.feature_count()];
        let err = predictor
            .predict_row_raw(&row)
            .expect_err("multiclass must reject predict_row_raw");
        assert!(matches!(err, PredictorError::ContractViolation(_)));
        let err = predictor
            .predict_batch_raw(&[row])
            .expect_err("multiclass must reject predict_batch_raw");
        assert!(matches!(err, PredictorError::ContractViolation(_)));
    }

    #[test]
    fn convert_bin_thresholds_rejects_double_conversion() {
        let artifact = build_categorical_artifact();
        let mut predictor = Predictor::from_artifact_bytes(&artifact).expect("load");
        predictor
            .convert_bin_thresholds_to_float_prebinned()
            .expect("first conversion succeeds");
        assert!(matches!(
            predictor.convert_bin_thresholds_to_float_prebinned(),
            Err(PredictorError::ContractViolation(_))
        ));
        assert!(matches!(
            predictor.convert_bin_thresholds_to_float(&[0.0, 0.0], &[1.0, 1.0], 15),
            Err(PredictorError::ContractViolation(_))
        ));
        assert!(matches!(
            predictor.convert_bin_thresholds_to_float_quantile(&[vec![0.5], vec![0.5]]),
            Err(PredictorError::ContractViolation(_))
        ));
    }

    #[test]
    fn categorical_goes_left_handles_non_finite_negative_and_oob_ids() {
        let bs = [0b0000_0011_u8]; // categories 0 and 1 go left
        assert!(categorical_goes_left(0.0, &bs, false));
        assert!(categorical_goes_left(1.0, &bs, false));
        assert!(!categorical_goes_left(2.0, &bs, true));
        for edge in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            -0.01,
            100.0,
            70_000.0,
        ] {
            assert!(
                categorical_goes_left(edge, &bs, true),
                "edge={edge} should follow default_left=true"
            );
            assert!(
                !categorical_goes_left(edge, &bs, false),
                "edge={edge} should follow default_left=false"
            );
        }
    }
}
