//! Lossless safe-Rust QuickScorer / RapidScorer CPU predictor.
//!
//! Translates eligible `CompactPredictorTree` ensembles (continuous splits,
//! constant leaves, no categorical nodes or piecewise-linear leaves) into
//! cache-friendly blocks of up to 64 trees with sorted thresholds (merging
//! identical `(feature, threshold, word_id)` splits) and precomputed NaN masks.
//!
//! For single-word blocks (`<= 64` leaves per tree, depth `<= 6`), evaluation
//! uses a feature-outer tiled layout over 32 rows at a time so each feature's
//! sorted threshold/mask stream (`~1.5 KB`) stays L1d-resident across the tile,
//! scanning 4 splits at a time with zero inner-loop branches and zero bounds
//! checks. Leaf values are summed in exact original tree order so predictions
//! are bit-identical (`to_bits()`) to `CompactPredictorTree`.
//!
//! Multi-word trees (`> 64` leaves) remain fully supported and bit-exact inside
//! [`QuickScorerEnsemble`], while `Predictor` only dispatches single-word
//! ensembles on the hot path because deep trees (`depth >= 7`) perform far fewer
//! operations with standard tree traversal.

use crate::{
    CompactPredictorTree, PostTransformKind, should_parallel_predict_batch, softmax_in_place,
};
use rayon::prelude::*;

/// Maximum number of trees packed into one QuickScorer block.
const BLOCK_SIZE: usize = 64;
/// Number of rows processed together in the feature-outer single-word kernel.
const TILE_ROWS: usize = 32;
/// Minimum tree count in an ensemble before building QuickScorer tables.
pub(crate) const MIN_QUICKSCORER_TREES: usize = 16;
/// Minimum batch row count before dispatching to QuickScorer.
pub(crate) const MIN_QUICKSCORER_ROWS: usize = 8;

#[derive(Debug, Clone)]
struct QuickScorerBlock {
    num_trees: usize,
    all_single_word: bool,
    total_words: usize,
    tree_word_base: Vec<u16>,
    tree_word_count: Vec<u16>,
    tree_leaf_base: Vec<u32>,
    leaf_values: Vec<f32>,
    /// Maps block-local active feature index -> ensemble `active_features` index.
    feat_compact: Vec<u32>,
    /// Length `feat_compact.len() + 1`, indexing into `split_thr`, `split_mask`,
    /// and `split_wid_u8` (single-word) / `split_wid_u16` (multi-word). Each
    /// feature slice is padded to a multiple of 4 with at least one `f32::NAN`
    /// sentinel entry `(NAN, 0, u64::MAX)`.
    feat_split_begin: Vec<u32>,
    /// Length `feat_compact.len() + 1`, indexing into `nan_wid` and `nan_mask`.
    feat_nan_begin: Vec<u32>,
    split_thr: Vec<f32>,
    split_mask: Vec<u64>,
    /// Populated when `all_single_word == true` (compact 1-byte tree indices `0..63`).
    split_wid_u8: Vec<u8>,
    /// Populated when `all_single_word == false`.
    split_wid_u16: Vec<u16>,
    nan_wid: Vec<u16>,
    nan_mask: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct QuickScorerEnsemble {
    num_trees: usize,
    use_float_thresholds: bool,
    all_single_word: bool,
    /// Sorted unique model feature indices referenced by at least one split.
    active_features: Vec<usize>,
    blocks: Vec<QuickScorerBlock>,
    /// Maximum `total_words` across multi-word blocks (`0` if all blocks are single-word).
    max_multi_words: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct HybridQuickScorer {
    pub(crate) qs: QuickScorerEnsemble,
    pub(crate) fallback_tree_indices: Vec<usize>,
    eligible_tree_indices: Vec<usize>,
    tree_count: usize,
}

/// Checks whether a single tree satisfies QuickScorer's single-word requirements:
/// non-empty, numeric-only, constant leaves, non-NaN thresholds, valid feature
/// indices, cycle-free, and at most 64 leaves.
pub(crate) fn is_tree_eligible_for_quickscorer(
    tree: &CompactPredictorTree,
    feature_count: usize,
) -> bool {
    if feature_count == 0
        || !tree.linear_leaves.is_empty()
        || !tree.categorical_bitsets.is_empty()
        || tree.nodes.is_empty()
    {
        return false;
    }
    if tree.nodes.get(tree.root_index as usize).is_none() {
        return false;
    }
    let mut visited = vec![false; tree.nodes.len()];
    let mut stack = vec![(tree.root_index, 0usize)];
    let mut num_leaves = 0usize;
    while let Some((node_idx, depth)) = stack.pop() {
        if depth > tree.nodes.len() {
            return false;
        }
        let idx = node_idx as usize;
        let Some(&node) = tree.nodes.get(idx) else {
            return false;
        };
        if visited[idx] {
            return false;
        }
        visited[idx] = true;
        if node.is_categorical() || node.threshold_bin.is_nan() {
            return false;
        }
        if node.feature_index as usize >= feature_count {
            return false;
        }
        for child in [node.right_child, node.left_child] {
            if tree.nodes.get(child as usize).is_some() {
                stack.push((child, depth + 1));
            } else {
                num_leaves += 1;
                if num_leaves > 64 {
                    return false;
                }
            }
        }
    }
    num_leaves > 0
}

impl HybridQuickScorer {
    pub(crate) fn try_build(
        trees: &[CompactPredictorTree],
        feature_count: usize,
        use_float_thresholds: bool,
    ) -> Option<Self> {
        let mut eligible_indices = Vec::new();
        let mut fallback_tree_indices = Vec::new();
        for (idx, tree) in trees.iter().enumerate() {
            if is_tree_eligible_for_quickscorer(tree, feature_count) {
                eligible_indices.push(idx);
            } else {
                fallback_tree_indices.push(idx);
            }
        }
        if eligible_indices.len() < MIN_QUICKSCORER_TREES {
            return None;
        }
        let eligible_trees: Vec<CompactPredictorTree> = eligible_indices
            .iter()
            .map(|&idx| trees[idx].clone())
            .collect();
        let qs =
            QuickScorerEnsemble::try_build(&eligible_trees, feature_count, use_float_thresholds)
                .filter(QuickScorerEnsemble::all_single_word)?;
        Some(Self {
            qs,
            fallback_tree_indices,
            eligible_tree_indices: eligible_indices,
            tree_count: trees.len(),
        })
    }

    /// Accumulate eligible and fallback trees in the model's original order.
    pub(crate) fn eval_mixed<'a>(
        &self,
        row_count: usize,
        row_at: impl Fn(usize) -> &'a [f32] + Sync,
        baseline: f32,
        post_transform: PostTransformKind,
        fallback: impl Fn(f32, std::ops::Range<usize>, &[f32]) -> f32 + Sync,
    ) -> Vec<f32> {
        let mut predictions = vec![0.0; row_count];
        let run_chunk = |start: usize, chunk: &mut [f32]| {
            let mut tile = vec![0.0_f32; self.qs.active_features.len() * TILE_ROWS];
            let mut bvs = [[u64::MAX; BLOCK_SIZE]; TILE_ROWS];
            for (tile_idx, dst) in chunk.chunks_mut(TILE_ROWS).enumerate() {
                let tile_start = start + tile_idx * TILE_ROWS;
                for r in 0..dst.len() {
                    let row = row_at(tile_start + r);
                    for (slot, &feature) in self.qs.active_features.iter().enumerate() {
                        tile[slot * TILE_ROWS + r] = row[feature];
                    }
                }
                let mut out = [baseline; TILE_ROWS];
                let before_tree = |row, tree, acc| {
                    let end = self.eligible_tree_indices[tree];
                    let begin = if tree == 0 {
                        0
                    } else {
                        self.eligible_tree_indices[tree - 1] + 1
                    };
                    if begin == end {
                        acc
                    } else {
                        fallback(acc, begin..end, row_at(tile_start + row))
                    }
                };
                if self.qs.use_float_thresholds {
                    self.qs.eval_tile_with_order::<true>(
                        &tile,
                        TILE_ROWS,
                        dst.len(),
                        &mut out,
                        &mut bvs,
                        &mut [],
                        None,
                        before_tree,
                    );
                } else {
                    self.qs.eval_tile_with_order::<false>(
                        &tile,
                        TILE_ROWS,
                        dst.len(),
                        &mut out,
                        &mut bvs,
                        &mut [],
                        None,
                        before_tree,
                    );
                }
                let remaining = self.eligible_tree_indices.last().copied().unwrap() + 1;
                for (row, (value, raw)) in dst.iter_mut().zip(out).enumerate() {
                    let raw = if remaining < self.tree_count {
                        fallback(raw, remaining..self.tree_count, row_at(tile_start + row))
                    } else {
                        raw
                    };
                    *value = post_transform.apply(raw);
                }
            }
        };
        if should_parallel_predict_batch(row_count, self.tree_count) {
            let chunk_rows = row_count
                .div_ceil(rayon::current_num_threads() * 4)
                .max(TILE_ROWS * 4);
            predictions
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(i, chunk)| run_chunk(i * chunk_rows, chunk));
        } else {
            run_chunk(0, &mut predictions);
        }
        predictions
    }
}

struct RawSplit {
    feature: u32,
    threshold: f32,
    word_id: u16,
    mask: u64,
    default_left: bool,
}

struct TreeExtractContext<'a> {
    tree: &'a CompactPredictorTree,
    feature_count: usize,
    base_word: usize,
    visited: Vec<bool>,
    leaf_values: &'a mut Vec<f32>,
    splits: &'a mut Vec<RawSplit>,
}

impl<'a> TreeExtractContext<'a> {
    fn visit_node(&mut self, node_idx: u32, depth: usize) -> Option<(usize, usize)> {
        if depth > self.tree.nodes.len() {
            return None;
        }
        let idx = node_idx as usize;
        let node = *self.tree.nodes.get(idx)?;
        if self.visited[idx] {
            return None;
        }
        self.visited[idx] = true;

        if node.is_categorical() || node.threshold_bin.is_nan() {
            return None;
        }
        if node.feature_index as usize >= self.feature_count {
            return None;
        }

        let (lmin, lmax) = if self.tree.nodes.get(node.left_child as usize).is_some() {
            self.visit_node(node.left_child, depth + 1)?
        } else {
            let leaf_idx = self.leaf_values.len();
            self.leaf_values.push(node.left_leaf_value);
            (leaf_idx, leaf_idx)
        };

        let (_rmin, rmax) = if self.tree.nodes.get(node.right_child as usize).is_some() {
            self.visit_node(node.right_child, depth + 1)?
        } else {
            let leaf_idx = self.leaf_values.len();
            self.leaf_values.push(node.right_leaf_value);
            (leaf_idx, leaf_idx)
        };

        let w_start = lmin >> 6;
        let w_end = lmax >> 6;
        for w in w_start..=w_end {
            let global_word = self.base_word.checked_add(w)?;
            if global_word >= u16::MAX as usize {
                return None;
            }
            let lo = if w == w_start { lmin & 63 } else { 0 };
            let hi = if w == w_end { lmax & 63 } else { 63 };
            let width = hi - lo + 1;
            let zero_bits = if width == 64 {
                u64::MAX
            } else {
                ((1u64 << width) - 1) << lo
            };
            self.splits.push(RawSplit {
                feature: node.feature_index,
                threshold: node.threshold_bin,
                word_id: global_word as u16,
                mask: !zero_bits,
                default_left: node.default_left(),
            });
        }

        Some((lmin, rmax))
    }
}

#[inline(always)]
fn scan_unroll4_single<const USE_FLOAT: bool>(
    bv: &mut [u64; BLOCK_SIZE],
    x: f32,
    thrs: &[f32],
    wids: &[u8],
    masks: &[u64],
) {
    for ((t4, w4), m4) in thrs
        .chunks_exact(4)
        .zip(wids.chunks_exact(4))
        .zip(masks.chunks_exact(4))
    {
        let pass3 = if USE_FLOAT { x >= t4[3] } else { x > t4[3] };
        if pass3 {
            bv[usize::from(w4[0]) & (BLOCK_SIZE - 1)] &= m4[0];
            bv[usize::from(w4[1]) & (BLOCK_SIZE - 1)] &= m4[1];
            bv[usize::from(w4[2]) & (BLOCK_SIZE - 1)] &= m4[2];
            bv[usize::from(w4[3]) & (BLOCK_SIZE - 1)] &= m4[3];
        } else {
            let pass0 = if USE_FLOAT { x >= t4[0] } else { x > t4[0] };
            if pass0 {
                bv[usize::from(w4[0]) & (BLOCK_SIZE - 1)] &= m4[0];
                let pass1 = if USE_FLOAT { x >= t4[1] } else { x > t4[1] };
                if pass1 {
                    bv[usize::from(w4[1]) & (BLOCK_SIZE - 1)] &= m4[1];
                    let pass2 = if USE_FLOAT { x >= t4[2] } else { x > t4[2] };
                    if pass2 {
                        bv[usize::from(w4[2]) & (BLOCK_SIZE - 1)] &= m4[2];
                    }
                }
            }
            break;
        }
    }
}

#[inline(always)]
fn scan_unroll4_multi<const USE_FLOAT: bool>(
    bv: &mut [u64],
    x: f32,
    thrs: &[f32],
    wids: &[u16],
    masks: &[u64],
) {
    for ((t4, w4), m4) in thrs
        .chunks_exact(4)
        .zip(wids.chunks_exact(4))
        .zip(masks.chunks_exact(4))
    {
        let pass3 = if USE_FLOAT { x >= t4[3] } else { x > t4[3] };
        if pass3 {
            bv[usize::from(w4[0])] &= m4[0];
            bv[usize::from(w4[1])] &= m4[1];
            bv[usize::from(w4[2])] &= m4[2];
            bv[usize::from(w4[3])] &= m4[3];
        } else {
            let pass0 = if USE_FLOAT { x >= t4[0] } else { x > t4[0] };
            if pass0 {
                bv[usize::from(w4[0])] &= m4[0];
                let pass1 = if USE_FLOAT { x >= t4[1] } else { x > t4[1] };
                if pass1 {
                    bv[usize::from(w4[1])] &= m4[1];
                    let pass2 = if USE_FLOAT { x >= t4[2] } else { x > t4[2] };
                    if pass2 {
                        bv[usize::from(w4[2])] &= m4[2];
                    }
                }
            }
            break;
        }
    }
}

impl QuickScorerEnsemble {
    /// Attempt to compile `trees` into a lossless QuickScorer ensemble.
    /// Returns `None` if ineligible (too few trees, categorical splits, linear
    /// leaves, NaN thresholds, malformed graph, or >`u16::MAX` words per block).
    pub(crate) fn try_build(
        trees: &[CompactPredictorTree],
        feature_count: usize,
        use_float_thresholds: bool,
    ) -> Option<Self> {
        if trees.len() < MIN_QUICKSCORER_TREES || feature_count == 0 {
            return None;
        }

        struct PendingBlock {
            num_trees: usize,
            all_single_word: bool,
            total_words: usize,
            tree_word_base: Vec<u16>,
            tree_word_count: Vec<u16>,
            tree_leaf_base: Vec<u32>,
            leaf_values: Vec<f32>,
            splits: Vec<RawSplit>,
        }

        let mut pending_blocks = Vec::with_capacity(trees.len().div_ceil(BLOCK_SIZE));
        let mut active_feature_flags = vec![false; feature_count];
        let mut max_multi_words = 0usize;
        let mut ensemble_all_single_word = true;

        for tree_chunk in trees.chunks(BLOCK_SIZE) {
            let num_trees = tree_chunk.len();
            let mut tree_word_base = Vec::with_capacity(num_trees);
            let mut tree_word_count = Vec::with_capacity(num_trees);
            let mut tree_leaf_base = Vec::with_capacity(num_trees + 1);
            let mut leaf_values = Vec::new();
            let mut splits = Vec::new();
            let mut total_words = 0usize;
            let mut all_single_word = true;

            for tree in tree_chunk {
                if !tree.linear_leaves.is_empty() || !tree.categorical_bitsets.is_empty() {
                    return None;
                }
                let base_word = total_words;
                let base_leaf = leaf_values.len();
                let mut tree_leaves = Vec::new();

                if tree.nodes.get(tree.root_index as usize).is_none() {
                    tree_leaves.push(0.0_f32);
                } else {
                    let mut ctx = TreeExtractContext {
                        tree,
                        feature_count,
                        base_word,
                        visited: vec![false; tree.nodes.len()],
                        leaf_values: &mut tree_leaves,
                        splits: &mut splits,
                    };
                    ctx.visit_node(tree.root_index, 0)?;
                }

                let num_leaves = tree_leaves.len();
                if num_leaves == 0 {
                    return None;
                }
                let num_words = num_leaves.div_ceil(64);
                let next_total_words = total_words.checked_add(num_words)?;
                if next_total_words > u16::MAX as usize {
                    return None;
                }
                if num_words != 1 {
                    all_single_word = false;
                    ensemble_all_single_word = false;
                }
                let next_leaf_len = base_leaf.checked_add(num_leaves)?;
                if next_leaf_len > u32::MAX as usize {
                    return None;
                }

                tree_word_base.push(base_word as u16);
                tree_word_count.push(num_words as u16);
                tree_leaf_base.push(base_leaf as u32);
                leaf_values.extend_from_slice(&tree_leaves);
                total_words = next_total_words;
            }
            tree_leaf_base.push(leaf_values.len() as u32);

            for s in &splits {
                active_feature_flags[s.feature as usize] = true;
            }
            if !all_single_word && total_words > max_multi_words {
                max_multi_words = total_words;
            }

            pending_blocks.push(PendingBlock {
                num_trees,
                all_single_word,
                total_words,
                tree_word_base,
                tree_word_count,
                tree_leaf_base,
                leaf_values,
                splits,
            });
        }

        let mut active_features = Vec::new();
        let mut feature_to_compact = vec![u32::MAX; feature_count];
        for (fi, &used) in active_feature_flags.iter().enumerate() {
            if used {
                feature_to_compact[fi] = active_features.len() as u32;
                active_features.push(fi);
            }
        }

        let mut blocks = Vec::with_capacity(pending_blocks.len());
        for mut pb in pending_blocks {
            pb.splits.sort_unstable_by(|a, b| {
                a.feature
                    .cmp(&b.feature)
                    .then_with(|| a.threshold.total_cmp(&b.threshold))
                    .then_with(|| a.word_id.cmp(&b.word_id))
            });

            let mut feat_compact = Vec::new();
            let mut feat_split_begin = Vec::new();
            let mut feat_nan_begin = Vec::new();
            let mut split_thr = Vec::new();
            let mut split_mask = Vec::new();
            let mut split_wid_u8 = Vec::new();
            let mut split_wid_u16 = Vec::new();
            let mut nan_wid = Vec::new();
            let mut nan_mask = Vec::new();

            let mut i = 0usize;
            while i < pb.splits.len() {
                let feature = pb.splits[i].feature;
                let mut f_end = i + 1;
                while f_end < pb.splits.len() && pb.splits[f_end].feature == feature {
                    f_end += 1;
                }
                let f_splits = &pb.splits[i..f_end];

                feat_compact.push(feature_to_compact[feature as usize]);
                feat_split_begin.push(split_thr.len() as u32);
                feat_nan_begin.push(nan_wid.len() as u32);

                // Emit sorted splits, merging only exact `(threshold, word_id)`
                // pairs (`==` merges `-0.0` and `+0.0` soundly). Keeping separate
                // entries for different `word_id`s eliminates the unpredictable
                // inner update-count branch in the hot loop.
                let mut j = 0usize;
                while j < f_splits.len() {
                    let thr = f_splits[j].threshold;
                    let mut t_end = j + 1;
                    while t_end < f_splits.len() && f_splits[t_end].threshold == thr {
                        t_end += 1;
                    }
                    let t_splits = &f_splits[j..t_end];

                    let push_entry =
                        |wid: u16,
                         mask: u64,
                         split_thr: &mut Vec<f32>,
                         split_mask: &mut Vec<u64>,
                         split_wid_u8: &mut Vec<u8>,
                         split_wid_u16: &mut Vec<u16>| {
                            if mask != u64::MAX {
                                split_thr.push(thr);
                                split_mask.push(mask);
                                if pb.all_single_word {
                                    split_wid_u8.push(wid as u8);
                                } else {
                                    split_wid_u16.push(wid);
                                }
                            }
                        };

                    if t_splits
                        .iter()
                        .any(|s| s.threshold.to_bits() != thr.to_bits())
                    {
                        let mut by_word: Vec<(u16, u64)> =
                            t_splits.iter().map(|s| (s.word_id, s.mask)).collect();
                        by_word.sort_unstable_by_key(|&(w, _)| w);
                        let mut k = 0usize;
                        while k < by_word.len() {
                            let wid = by_word[k].0;
                            let mut combined = by_word[k].1;
                            k += 1;
                            while k < by_word.len() && by_word[k].0 == wid {
                                combined &= by_word[k].1;
                                k += 1;
                            }
                            push_entry(
                                wid,
                                combined,
                                &mut split_thr,
                                &mut split_mask,
                                &mut split_wid_u8,
                                &mut split_wid_u16,
                            );
                        }
                    } else {
                        let mut k = 0usize;
                        while k < t_splits.len() {
                            let wid = t_splits[k].word_id;
                            let mut combined = t_splits[k].mask;
                            k += 1;
                            while k < t_splits.len() && t_splits[k].word_id == wid {
                                combined &= t_splits[k].mask;
                                k += 1;
                            }
                            push_entry(
                                wid,
                                combined,
                                &mut split_thr,
                                &mut split_mask,
                                &mut split_wid_u8,
                                &mut split_wid_u16,
                            );
                        }
                    }
                    j = t_end;
                }

                // Append at least one NaN sentinel and pad to a multiple of 4 so
                // `chunks_exact(4)` handles every entry with zero bounds checks.
                let start = *feat_split_begin.last().unwrap() as usize;
                let push_sentinel =
                    |split_thr: &mut Vec<f32>,
                     split_mask: &mut Vec<u64>,
                     split_wid_u8: &mut Vec<u8>,
                     split_wid_u16: &mut Vec<u16>| {
                        split_thr.push(f32::NAN);
                        split_mask.push(u64::MAX);
                        if pb.all_single_word {
                            split_wid_u8.push(0);
                        } else {
                            split_wid_u16.push(0);
                        }
                    };
                push_sentinel(
                    &mut split_thr,
                    &mut split_mask,
                    &mut split_wid_u8,
                    &mut split_wid_u16,
                );
                while !(split_thr.len() - start).is_multiple_of(4) {
                    push_sentinel(
                        &mut split_thr,
                        &mut split_mask,
                        &mut split_wid_u8,
                        &mut split_wid_u16,
                    );
                }

                // Pre-combine all NaN-goes-right (`!default_left`) masks per word_id.
                let mut nan_pairs: Vec<(u16, u64)> = f_splits
                    .iter()
                    .filter(|s| !s.default_left && s.mask != u64::MAX)
                    .map(|s| (s.word_id, s.mask))
                    .collect();
                if !nan_pairs.is_empty() {
                    nan_pairs.sort_unstable_by_key(|&(w, _)| w);
                    let mut k = 0usize;
                    while k < nan_pairs.len() {
                        let wid = nan_pairs[k].0;
                        let mut combined = nan_pairs[k].1;
                        k += 1;
                        while k < nan_pairs.len() && nan_pairs[k].0 == wid {
                            combined &= nan_pairs[k].1;
                            k += 1;
                        }
                        if combined != u64::MAX {
                            nan_wid.push(wid);
                            nan_mask.push(combined);
                        }
                    }
                }

                i = f_end;
            }

            feat_split_begin.push(split_thr.len() as u32);
            feat_nan_begin.push(nan_wid.len() as u32);

            blocks.push(QuickScorerBlock {
                num_trees: pb.num_trees,
                all_single_word: pb.all_single_word,
                total_words: pb.total_words,
                tree_word_base: pb.tree_word_base,
                tree_word_count: pb.tree_word_count,
                tree_leaf_base: pb.tree_leaf_base,
                leaf_values: pb.leaf_values,
                feat_compact,
                feat_split_begin,
                feat_nan_begin,
                split_thr,
                split_mask,
                split_wid_u8,
                split_wid_u16,
                nan_wid,
                nan_mask,
            });
        }

        Some(Self {
            num_trees: trees.len(),
            use_float_thresholds,
            all_single_word: ensemble_all_single_word,
            active_features,
            blocks,
            max_multi_words,
        })
    }

    #[inline]
    pub(crate) fn num_trees(&self) -> usize {
        self.num_trees
    }

    #[inline]
    pub(crate) fn all_single_word(&self) -> bool {
        self.all_single_word
    }

    /// Evaluate a tile of `rows_in_tile` (`<= TILE_ROWS`) rows using a feature-outer
    /// loop so each feature's sorted splits stay L1d-resident across the whole tile.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_tile_into<const USE_FLOAT: bool>(
        &self,
        tile: &[f32],
        tile_stride: usize,
        rows_in_tile: usize,
        out: &mut [f32; TILE_ROWS],
        bvs: &mut [[u64; BLOCK_SIZE]; TILE_ROWS],
        multi_bv: &mut [u64],
        feature_remap: Option<&[u32]>,
    ) {
        self.eval_tile_with_order::<USE_FLOAT>(
            tile,
            tile_stride,
            rows_in_tile,
            out,
            bvs,
            multi_bv,
            feature_remap,
            |_, _, acc| acc,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_tile_with_order<const USE_FLOAT: bool>(
        &self,
        tile: &[f32],
        tile_stride: usize,
        rows_in_tile: usize,
        out: &mut [f32; TILE_ROWS],
        bvs: &mut [[u64; BLOCK_SIZE]; TILE_ROWS],
        multi_bv: &mut [u64],
        feature_remap: Option<&[u32]>,
        before_tree: impl Fn(usize, usize, f32) -> f32,
    ) {
        let mut first_tree = 0;
        for blk in &self.blocks {
            if blk.all_single_word {
                for bv in &mut bvs[..rows_in_tile] {
                    bv[..blk.num_trees].fill(u64::MAX);
                }
                for (fi, &compact_idx) in blk.feat_compact.iter().enumerate() {
                    let slot_idx = match feature_remap {
                        Some(remap) => remap[compact_idx as usize] as usize,
                        None => compact_idx as usize,
                    };
                    let fvals =
                        &tile[slot_idx * tile_stride..slot_idx * tile_stride + rows_in_tile];
                    let s = blk.feat_split_begin[fi] as usize;
                    let e = blk.feat_split_begin[fi + 1] as usize;
                    let thrs = &blk.split_thr[s..e];
                    let wids = &blk.split_wid_u8[s..e];
                    let masks = &blk.split_mask[s..e];
                    let ns = blk.feat_nan_begin[fi] as usize;
                    let ne = blk.feat_nan_begin[fi + 1] as usize;
                    let nan_wids = &blk.nan_wid[ns..ne];
                    let nan_masks = &blk.nan_mask[ns..ne];

                    for (r, &x) in fvals.iter().enumerate() {
                        let bv = &mut bvs[r];
                        if x.is_nan() {
                            for (&wid, &mask) in nan_wids.iter().zip(nan_masks) {
                                bv[usize::from(wid) & (BLOCK_SIZE - 1)] &= mask;
                            }
                            continue;
                        }
                        scan_unroll4_single::<USE_FLOAT>(bv, x, thrs, wids, masks);
                    }
                }
                for r in 0..rows_in_tile {
                    let mut acc = out[r];
                    let bv = &bvs[r];
                    for (t, &leaf_base) in blk.tree_leaf_base[..blk.num_trees].iter().enumerate() {
                        acc = before_tree(r, first_tree + t, acc);
                        acc +=
                            blk.leaf_values[leaf_base as usize + bv[t].trailing_zeros() as usize];
                    }
                    out[r] = acc;
                }
            } else {
                // Multi-word fallback inside QuickScorerEnsemble: process row by row.
                let bv = &mut multi_bv[..blk.total_words];
                for (r, acc_slot) in out[..rows_in_tile].iter_mut().enumerate() {
                    bv.fill(u64::MAX);
                    for (fi, &compact_idx) in blk.feat_compact.iter().enumerate() {
                        let slot_idx = match feature_remap {
                            Some(remap) => remap[compact_idx as usize] as usize,
                            None => compact_idx as usize,
                        };
                        let x = tile[slot_idx * tile_stride + r];
                        if x.is_nan() {
                            let ns = blk.feat_nan_begin[fi] as usize;
                            let ne = blk.feat_nan_begin[fi + 1] as usize;
                            for (&wid, &mask) in
                                blk.nan_wid[ns..ne].iter().zip(&blk.nan_mask[ns..ne])
                            {
                                bv[usize::from(wid)] &= mask;
                            }
                            continue;
                        }
                        let s = blk.feat_split_begin[fi] as usize;
                        let e = blk.feat_split_begin[fi + 1] as usize;
                        scan_unroll4_multi::<USE_FLOAT>(
                            bv,
                            x,
                            &blk.split_thr[s..e],
                            &blk.split_wid_u16[s..e],
                            &blk.split_mask[s..e],
                        );
                    }
                    let mut acc = *acc_slot;
                    for t in 0..blk.num_trees {
                        acc = before_tree(r, first_tree + t, acc);
                        let w_base = blk.tree_word_base[t] as usize;
                        let w_count = blk.tree_word_count[t] as usize;
                        let l_base = blk.tree_leaf_base[t] as usize;
                        for w in 0..w_count {
                            let word = bv[w_base + w];
                            if word != 0 {
                                acc += blk.leaf_values
                                    [l_base + (w << 6) + word.trailing_zeros() as usize];
                                break;
                            }
                        }
                    }
                    *acc_slot = acc;
                }
            }
            first_tree += blk.num_trees;
        }
    }

    fn eval_dense_chunk_impl<const USE_FLOAT: bool>(
        &self,
        values: &[f32],
        feature_count: usize,
        baseline: f32,
        post_transform: PostTransformKind,
        out_chunk: &mut [f32],
    ) {
        let num_active = self.active_features.len();
        let mut tile = vec![0.0_f32; num_active * TILE_ROWS];
        let mut bvs = [[u64::MAX; BLOCK_SIZE]; TILE_ROWS];
        let mut multi_bv = if self.max_multi_words > 0 {
            vec![u64::MAX; self.max_multi_words]
        } else {
            Vec::new()
        };
        let mut out = [0.0_f32; TILE_ROWS];

        let chunk_rows = out_chunk.len();
        let mut tile_start = 0usize;
        while tile_start < chunk_rows {
            let tile_rows = (chunk_rows - tile_start).min(TILE_ROWS);
            for r in 0..tile_rows {
                let row =
                    &values[(tile_start + r) * feature_count..(tile_start + r + 1) * feature_count];
                for (slot_idx, &feat_idx) in self.active_features.iter().enumerate() {
                    tile[slot_idx * TILE_ROWS + r] = row[feat_idx];
                }
            }
            out[..tile_rows].fill(baseline);
            self.eval_tile_into::<USE_FLOAT>(
                &tile,
                TILE_ROWS,
                tile_rows,
                &mut out,
                &mut bvs,
                &mut multi_bv,
                None,
            );
            for (dst, &raw) in out_chunk[tile_start..tile_start + tile_rows]
                .iter_mut()
                .zip(&out[..tile_rows])
            {
                *dst = post_transform.apply(raw);
            }
            tile_start += tile_rows;
        }
    }

    pub(crate) fn eval_dense(
        &self,
        values: &[f32],
        row_count: usize,
        feature_count: usize,
        baseline: f32,
        post_transform: PostTransformKind,
    ) -> Vec<f32> {
        let mut predictions = vec![0.0_f32; row_count];
        let parallel = should_parallel_predict_batch(row_count, self.num_trees);
        if parallel {
            let num_threads = rayon::current_num_threads().max(1);
            let chunk_rows = (row_count.div_ceil(num_threads * 4)).max(TILE_ROWS * 4);
            let chunk_rows = (chunk_rows + TILE_ROWS - 1) & !(TILE_ROWS - 1);
            if self.use_float_thresholds {
                predictions
                    .par_chunks_mut(chunk_rows)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        let start = ci * chunk_rows;
                        let slice = &values
                            [start * feature_count..(start + out_chunk.len()) * feature_count];
                        self.eval_dense_chunk_impl::<true>(
                            slice,
                            feature_count,
                            baseline,
                            post_transform,
                            out_chunk,
                        );
                    });
            } else {
                predictions
                    .par_chunks_mut(chunk_rows)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        let start = ci * chunk_rows;
                        let slice = &values
                            [start * feature_count..(start + out_chunk.len()) * feature_count];
                        self.eval_dense_chunk_impl::<false>(
                            slice,
                            feature_count,
                            baseline,
                            post_transform,
                            out_chunk,
                        );
                    });
            }
        } else if self.use_float_thresholds {
            self.eval_dense_chunk_impl::<true>(
                values,
                feature_count,
                baseline,
                post_transform,
                &mut predictions,
            );
        } else {
            self.eval_dense_chunk_impl::<false>(
                values,
                feature_count,
                baseline,
                post_transform,
                &mut predictions,
            );
        }
        predictions
    }

    pub(crate) fn eval_dense_bytes(
        &self,
        bytes: &[u8],
        row_count: usize,
        feature_count: usize,
        baseline: f32,
        post_transform: PostTransformKind,
    ) -> Vec<f32> {
        let mut predictions = vec![0.0_f32; row_count];
        let row_bytes = feature_count * std::mem::size_of::<f32>();
        let parallel = should_parallel_predict_batch(row_count, self.num_trees);
        let run_chunk = |row_start: usize, out_chunk: &mut [f32]| {
            if self.use_float_thresholds {
                self.eval_bytes_chunk_impl::<true>(
                    bytes,
                    row_start,
                    row_bytes,
                    baseline,
                    post_transform,
                    out_chunk,
                );
            } else {
                self.eval_bytes_chunk_impl::<false>(
                    bytes,
                    row_start,
                    row_bytes,
                    baseline,
                    post_transform,
                    out_chunk,
                );
            }
        };

        if parallel {
            let num_threads = rayon::current_num_threads().max(1);
            let chunk_rows = (row_count.div_ceil(num_threads * 4)).max(TILE_ROWS * 4);
            let chunk_rows = (chunk_rows + TILE_ROWS - 1) & !(TILE_ROWS - 1);
            predictions
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(ci, out_chunk)| run_chunk(ci * chunk_rows, out_chunk));
        } else {
            run_chunk(0, &mut predictions);
        }
        predictions
    }

    fn eval_bytes_chunk_impl<const USE_FLOAT: bool>(
        &self,
        bytes: &[u8],
        row_start: usize,
        row_bytes: usize,
        baseline: f32,
        post_transform: PostTransformKind,
        out_chunk: &mut [f32],
    ) {
        let num_active = self.active_features.len();
        let mut tile = vec![0.0_f32; num_active * TILE_ROWS];
        let mut bvs = [[u64::MAX; BLOCK_SIZE]; TILE_ROWS];
        let mut multi_bv = if self.max_multi_words > 0 {
            vec![u64::MAX; self.max_multi_words]
        } else {
            Vec::new()
        };
        let mut out = [0.0_f32; TILE_ROWS];

        let chunk_rows = out_chunk.len();
        let mut tile_start = 0usize;
        while tile_start < chunk_rows {
            let tile_rows = (chunk_rows - tile_start).min(TILE_ROWS);
            for r in 0..tile_rows {
                let byte_base = (row_start + tile_start + r) * row_bytes;
                for (slot_idx, &feat_idx) in self.active_features.iter().enumerate() {
                    let bi = byte_base + feat_idx * 4;
                    tile[slot_idx * TILE_ROWS + r] = f32::from_ne_bytes([
                        bytes[bi],
                        bytes[bi + 1],
                        bytes[bi + 2],
                        bytes[bi + 3],
                    ]);
                }
            }
            out[..tile_rows].fill(baseline);
            self.eval_tile_into::<USE_FLOAT>(
                &tile,
                TILE_ROWS,
                tile_rows,
                &mut out,
                &mut bvs,
                &mut multi_bv,
                None,
            );
            for (dst, &raw) in out_chunk[tile_start..tile_start + tile_rows]
                .iter_mut()
                .zip(&out[..tile_rows])
            {
                *dst = post_transform.apply(raw);
            }
            tile_start += tile_rows;
        }
    }

    pub(crate) fn eval_rows(
        &self,
        rows: &[Vec<f32>],
        baseline: f32,
        post_transform: PostTransformKind,
    ) -> Vec<f32> {
        let row_count = rows.len();
        let mut predictions = vec![0.0_f32; row_count];
        let parallel = should_parallel_predict_batch(row_count, self.num_trees);
        let run_chunk = |row_start: usize, out_chunk: &mut [f32]| {
            if self.use_float_thresholds {
                self.eval_rows_chunk_impl::<true>(
                    &rows[row_start..row_start + out_chunk.len()],
                    baseline,
                    post_transform,
                    out_chunk,
                );
            } else {
                self.eval_rows_chunk_impl::<false>(
                    &rows[row_start..row_start + out_chunk.len()],
                    baseline,
                    post_transform,
                    out_chunk,
                );
            }
        };

        if parallel {
            let num_threads = rayon::current_num_threads().max(1);
            let chunk_rows = (row_count.div_ceil(num_threads * 4)).max(TILE_ROWS * 4);
            let chunk_rows = (chunk_rows + TILE_ROWS - 1) & !(TILE_ROWS - 1);
            predictions
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(ci, out_chunk)| run_chunk(ci * chunk_rows, out_chunk));
        } else {
            run_chunk(0, &mut predictions);
        }
        predictions
    }

    fn eval_rows_chunk_impl<const USE_FLOAT: bool>(
        &self,
        rows: &[Vec<f32>],
        baseline: f32,
        post_transform: PostTransformKind,
        out_chunk: &mut [f32],
    ) {
        let num_active = self.active_features.len();
        let mut tile = vec![0.0_f32; num_active * TILE_ROWS];
        let mut bvs = [[u64::MAX; BLOCK_SIZE]; TILE_ROWS];
        let mut multi_bv = if self.max_multi_words > 0 {
            vec![u64::MAX; self.max_multi_words]
        } else {
            Vec::new()
        };
        let mut out = [0.0_f32; TILE_ROWS];

        let chunk_rows = rows.len();
        let mut tile_start = 0usize;
        while tile_start < chunk_rows {
            let tile_rows = (chunk_rows - tile_start).min(TILE_ROWS);
            for r in 0..tile_rows {
                let row = &rows[tile_start + r];
                for (slot_idx, &feat_idx) in self.active_features.iter().enumerate() {
                    tile[slot_idx * TILE_ROWS + r] = row[feat_idx];
                }
            }
            out[..tile_rows].fill(baseline);
            self.eval_tile_into::<USE_FLOAT>(
                &tile,
                TILE_ROWS,
                tile_rows,
                &mut out,
                &mut bvs,
                &mut multi_bv,
                None,
            );
            for (dst, &raw) in out_chunk[tile_start..tile_start + tile_rows]
                .iter_mut()
                .zip(&out[..tile_rows])
            {
                *dst = post_transform.apply(raw);
            }
            tile_start += tile_rows;
        }
    }
}

/// Evaluate a multiclass ensemble from a flat row-major slice, sharing one
/// transposed L1 active-feature tile across all classes and avoiding per-row
/// heap allocations.
pub(crate) fn eval_dense_multiclass(
    class_qs: &[&QuickScorerEnsemble],
    baselines: &[f32],
    values: &[f32],
    row_count: usize,
    feature_count: usize,
) -> Vec<f32> {
    let k = class_qs.len();
    let total_trees: usize = class_qs.iter().map(|qs| qs.num_trees()).sum();
    let use_float = class_qs[0].use_float_thresholds;

    let mut used = vec![false; feature_count];
    let mut max_multi_words = 0usize;
    for qs in class_qs {
        for &fi in &qs.active_features {
            used[fi] = true;
        }
        if qs.max_multi_words > max_multi_words {
            max_multi_words = qs.max_multi_words;
        }
    }
    let mut union_features = Vec::new();
    let mut feat_to_union = vec![u32::MAX; feature_count];
    for (fi, &is_used) in used.iter().enumerate() {
        if is_used {
            feat_to_union[fi] = union_features.len() as u32;
            union_features.push(fi);
        }
    }
    let remaps: Vec<Vec<u32>> = class_qs
        .iter()
        .map(|qs| {
            qs.active_features
                .iter()
                .map(|&fi| feat_to_union[fi])
                .collect()
        })
        .collect();

    let mut output = vec![0.0_f32; row_count * k];
    let parallel = should_parallel_predict_batch(row_count, total_trees);

    let run_chunk = |row_start: usize, out_chunk: &mut [f32]| {
        let chunk_rows = out_chunk.len() / k;
        let slice = &values[row_start * feature_count..(row_start + chunk_rows) * feature_count];
        if use_float {
            eval_multiclass_chunk_impl::<true>(
                class_qs,
                baselines,
                &union_features,
                &remaps,
                max_multi_words,
                slice,
                feature_count,
                out_chunk,
            );
        } else {
            eval_multiclass_chunk_impl::<false>(
                class_qs,
                baselines,
                &union_features,
                &remaps,
                max_multi_words,
                slice,
                feature_count,
                out_chunk,
            );
        }
    };

    if parallel {
        let num_threads = rayon::current_num_threads().max(1);
        let chunk_rows = (row_count.div_ceil(num_threads * 4)).max(TILE_ROWS * 4);
        let chunk_rows = (chunk_rows + TILE_ROWS - 1) & !(TILE_ROWS - 1);
        output
            .par_chunks_mut(chunk_rows * k)
            .enumerate()
            .for_each(|(ci, out_chunk)| run_chunk(ci * chunk_rows, out_chunk));
    } else {
        run_chunk(0, &mut output);
    }
    output
}

#[allow(clippy::too_many_arguments)]
fn eval_multiclass_chunk_impl<const USE_FLOAT: bool>(
    class_qs: &[&QuickScorerEnsemble],
    baselines: &[f32],
    union_features: &[usize],
    remaps: &[Vec<u32>],
    max_multi_words: usize,
    values: &[f32],
    feature_count: usize,
    out_chunk: &mut [f32],
) {
    let k = class_qs.len();
    let chunk_rows = out_chunk.len() / k;
    let mut tile = vec![0.0_f32; union_features.len() * TILE_ROWS];
    let mut bvs = [[u64::MAX; BLOCK_SIZE]; TILE_ROWS];
    let mut multi_bv = if max_multi_words > 0 {
        vec![u64::MAX; max_multi_words]
    } else {
        Vec::new()
    };
    let mut out = [0.0_f32; TILE_ROWS];

    let mut tile_start = 0usize;
    while tile_start < chunk_rows {
        let tile_rows = (chunk_rows - tile_start).min(TILE_ROWS);
        for r in 0..tile_rows {
            let row =
                &values[(tile_start + r) * feature_count..(tile_start + r + 1) * feature_count];
            for (slot_idx, &feat_idx) in union_features.iter().enumerate() {
                tile[slot_idx * TILE_ROWS + r] = row[feat_idx];
            }
        }
        for c in 0..k {
            out[..tile_rows].fill(baselines[c]);
            class_qs[c].eval_tile_into::<USE_FLOAT>(
                &tile,
                TILE_ROWS,
                tile_rows,
                &mut out,
                &mut bvs,
                &mut multi_bv,
                Some(&remaps[c]),
            );
            for (r, &logit) in out[..tile_rows].iter().enumerate() {
                out_chunk[(tile_start + r) * k + c] = logit;
            }
        }
        for r in 0..tile_rows {
            let dst = &mut out_chunk[(tile_start + r) * k..(tile_start + r + 1) * k];
            softmax_in_place(dst);
        }
        tile_start += tile_rows;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CompactPredictorNode, NO_COMPACT_INDEX, NODE_FLAG_CATEGORICAL, NODE_FLAG_DEFAULT_LEFT,
        PostTransformKind, predict_tree_contribution,
    };

    fn make_node(
        feature_index: u32,
        threshold_bin: f32,
        left_child: u32,
        right_child: u32,
        left_leaf_value: f32,
        right_leaf_value: f32,
        default_left: bool,
    ) -> CompactPredictorNode {
        CompactPredictorNode {
            feature_index,
            threshold_bin,
            left_child,
            right_child,
            left_leaf_value,
            right_leaf_value,
            categorical_index: NO_COMPACT_INDEX,
            left_linear_index: NO_COMPACT_INDEX,
            right_linear_index: NO_COMPACT_INDEX,
            flags: if default_left {
                NODE_FLAG_DEFAULT_LEFT
            } else {
                0
            },
        }
    }

    fn build_full_tree(
        depth: usize,
        feature_count: usize,
        seed: u64,
        float_mode: bool,
    ) -> CompactPredictorTree {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u64 = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let mut nodes = Vec::new();
        fn rec(
            d: usize,
            max_d: usize,
            feature_count: usize,
            float_mode: bool,
            next_u64: &mut impl FnMut() -> u64,
            nodes: &mut Vec<CompactPredictorNode>,
        ) -> u32 {
            let idx = nodes.len() as u32;
            nodes.push(make_node(
                0,
                0.0,
                NO_COMPACT_INDEX,
                NO_COMPACT_INDEX,
                0.0,
                0.0,
                false,
            ));
            let feat = (next_u64() as usize % feature_count) as u32;
            let thr = match next_u64() % 20 {
                0 => -0.0_f32,
                1 => 0.0_f32,
                2 => f32::NEG_INFINITY,
                3 => f32::INFINITY,
                _ => {
                    let v = ((next_u64() % 11) as f32) - 5.0;
                    if float_mode { v * 0.5 } else { v }
                }
            };
            let default_left = (next_u64() & 1) != 0;
            let (lc, ll) = if d + 1 < max_d && !next_u64().is_multiple_of(10) {
                (
                    rec(d + 1, max_d, feature_count, float_mode, next_u64, nodes),
                    0.0,
                )
            } else {
                let val = ((next_u64() % 201) as f32 - 100.0) * 0.0137;
                (NO_COMPACT_INDEX, val)
            };
            let (rc, rl) = if d + 1 < max_d && !next_u64().is_multiple_of(10) {
                (
                    rec(d + 1, max_d, feature_count, float_mode, next_u64, nodes),
                    0.0,
                )
            } else {
                let val = ((next_u64() % 201) as f32 - 100.0) * 0.0173;
                (NO_COMPACT_INDEX, val)
            };
            nodes[idx as usize] = make_node(feat, thr, lc, rc, ll, rl, default_left);
            idx
        }
        let root = rec(
            0,
            depth,
            feature_count,
            float_mode,
            &mut next_u64,
            &mut nodes,
        );
        CompactPredictorTree {
            nodes,
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: root,
            tree_weight: 1.0,
        }
    }

    fn make_edge_rows(row_count: usize, feature_count: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next_u64 = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let specials = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0_f32,
            0.0_f32,
            -5.0,
            -2.5,
            -1.0,
            0.5,
            1.0,
            2.5,
            5.0,
        ];
        let mut data = Vec::with_capacity(row_count * feature_count);
        for r in 0..row_count {
            for f in 0..feature_count {
                let pick = next_u64() % 16;
                let v = if r == 7 && f == 0 {
                    f32::NAN
                } else if (pick as usize) < specials.len() {
                    specials[pick as usize]
                } else {
                    (((next_u64() % 1001) as f32) - 500.0) * 0.01
                };
                data.push(v);
            }
        }
        data
    }

    fn reference_predict(
        trees: &[CompactPredictorTree],
        use_float: bool,
        baseline: f32,
        post_transform: PostTransformKind,
        data: &[f32],
        row_count: usize,
        feature_count: usize,
    ) -> Vec<f32> {
        (0..row_count)
            .map(|r| {
                let row = &data[r * feature_count..(r + 1) * feature_count];
                let mut acc = baseline;
                for tree in trees {
                    acc += predict_tree_contribution(tree, row, use_float);
                }
                post_transform.apply(acc)
            })
            .collect()
    }

    fn assert_bit_exact(actual: &[f32], expected: &[f32], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{ctx} row {i}: actual={a} ({:#x}) != expected={e} ({:#x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn bit_exact_single_word_and_empty_trees_all_boundaries() {
        let feature_count = 8;
        let baseline = 0.37_f32;
        for &use_float in &[false, true] {
            let mut trees: Vec<CompactPredictorTree> = (0..70)
                .map(|i| {
                    if i == 0 || i == 17 || i == 63 || i == 69 {
                        CompactPredictorTree {
                            nodes: Vec::new(),
                            categorical_bitsets: Vec::new(),
                            linear_leaves: Vec::new(),
                            root_index: NO_COMPACT_INDEX,
                            tree_weight: 1.0,
                        }
                    } else {
                        build_full_tree(5, feature_count, i as u64 + 10, use_float)
                    }
                })
                .collect();
            trees[1].nodes[0].feature_index = 0;
            trees[1].nodes[0].threshold_bin = -0.0;
            trees[2].nodes[0].feature_index = 0;
            trees[2].nodes[0].threshold_bin = 0.0;

            let qs = QuickScorerEnsemble::try_build(&trees, feature_count, use_float)
                .expect("ensemble should be eligible");
            assert!(qs.all_single_word());

            for &post in &[
                PostTransformKind::Identity,
                PostTransformKind::Sigmoid,
                PostTransformKind::ExpClamped,
            ] {
                for &row_count in &[1usize, 7, 8, 9, 31, 32, 33, 63, 64, 65, 130, 500] {
                    let mut data = make_edge_rows(row_count, feature_count, 99 + row_count as u64);
                    if row_count >= 16 {
                        for item in &mut data[8 * feature_count..16 * feature_count] {
                            *item = f32::NAN;
                        }
                    }
                    let expected = reference_predict(
                        &trees,
                        use_float,
                        baseline,
                        post,
                        &data,
                        row_count,
                        feature_count,
                    );
                    let actual_dense =
                        qs.eval_dense(&data, row_count, feature_count, baseline, post);
                    assert_bit_exact(
                        &actual_dense,
                        &expected,
                        &format!(
                            "single_word float={use_float} post={post:?} rows={row_count} dense"
                        ),
                    );

                    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let actual_bytes =
                        qs.eval_dense_bytes(&bytes, row_count, feature_count, baseline, post);
                    assert_bit_exact(
                        &actual_bytes,
                        &expected,
                        &format!(
                            "single_word float={use_float} post={post:?} rows={row_count} bytes"
                        ),
                    );

                    let rows: Vec<Vec<f32>> =
                        data.chunks(feature_count).map(<[f32]>::to_vec).collect();
                    let actual_rows = qs.eval_rows(&rows, baseline, post);
                    assert_bit_exact(
                        &actual_rows,
                        &expected,
                        &format!(
                            "single_word float={use_float} post={post:?} rows={row_count} rows"
                        ),
                    );
                }
            }
        }
    }

    #[test]
    fn bit_exact_multi_word_trees_gt_64_leaves() {
        let feature_count = 12;
        let baseline = -1.25_f32;
        for &use_float in &[false, true] {
            let trees: Vec<CompactPredictorTree> = (0..24)
                .map(|i| build_full_tree(8, feature_count, 1000 + i as u64, use_float))
                .collect();
            let qs = QuickScorerEnsemble::try_build(&trees, feature_count, use_float)
                .expect("multi-word ensemble should be eligible");
            assert!(
                !qs.all_single_word(),
                "expected multi-word block for depth 8 trees"
            );
            for &row_count in &[1usize, 7, 8, 9, 31, 32, 33, 63, 64, 65, 130, 500] {
                let data = make_edge_rows(row_count, feature_count, 500 + row_count as u64);
                let expected = reference_predict(
                    &trees,
                    use_float,
                    baseline,
                    PostTransformKind::Identity,
                    &data,
                    row_count,
                    feature_count,
                );
                let actual = qs.eval_dense(
                    &data,
                    row_count,
                    feature_count,
                    baseline,
                    PostTransformKind::Identity,
                );
                assert_bit_exact(
                    &actual,
                    &expected,
                    &format!("multi_word float={use_float} rows={row_count}"),
                );
            }
        }
    }

    #[test]
    fn ineligible_trees_return_none() {
        let feature_count = 4;
        let base_trees: Vec<CompactPredictorTree> = (0..MIN_QUICKSCORER_TREES)
            .map(|i| build_full_tree(3, feature_count, i as u64, false))
            .collect();
        assert!(QuickScorerEnsemble::try_build(&base_trees[..15], feature_count, false).is_none());

        let mut cat_trees = base_trees.clone();
        cat_trees[0].nodes[0].flags |= NODE_FLAG_CATEGORICAL;
        assert!(QuickScorerEnsemble::try_build(&cat_trees, feature_count, false).is_none());

        let mut lin_trees = base_trees.clone();
        lin_trees[0].linear_leaves.push(crate::LinearLeafCompact {
            intercept: 0.1,
            weights: vec![1.0],
            feature_indices: vec![0],
            feature_means: vec![0.0],
            feature_inv_stds: vec![1.0],
        });
        assert!(QuickScorerEnsemble::try_build(&lin_trees, feature_count, false).is_none());

        let mut nan_trees = base_trees.clone();
        nan_trees[0].nodes[0].threshold_bin = f32::NAN;
        assert!(QuickScorerEnsemble::try_build(&nan_trees, feature_count, false).is_none());

        let mut oob_trees = base_trees.clone();
        oob_trees[0].nodes[0].feature_index = feature_count as u32;
        assert!(QuickScorerEnsemble::try_build(&oob_trees, feature_count, false).is_none());

        let mut cyc_trees = base_trees;
        cyc_trees[0].nodes[0].left_child = 0;
        assert!(QuickScorerEnsemble::try_build(&cyc_trees, feature_count, false).is_none());
    }

    #[test]
    fn bit_exact_multiclass_shared_tile() {
        let feature_count = 10;
        let k = 4;
        let baselines = vec![0.1_f32, -0.2, 0.05, 0.3];
        for &use_float in &[false, true] {
            let class_trees: Vec<Vec<CompactPredictorTree>> = (0..k)
                .map(|c| {
                    (0..20)
                        .map(|t| build_full_tree(5, feature_count, (c * 100 + t) as u64, use_float))
                        .collect()
                })
                .collect();
            let class_qs: Vec<QuickScorerEnsemble> = class_trees
                .iter()
                .map(|ts| QuickScorerEnsemble::try_build(ts, feature_count, use_float).unwrap())
                .collect();

            for &row_count in &[8usize, 9, 31, 32, 33, 63, 64, 65, 130, 500] {
                let data = make_edge_rows(row_count, feature_count, 777 + row_count as u64);
                let mut expected = Vec::with_capacity(row_count * k);
                for r in 0..row_count {
                    let row = &data[r * feature_count..(r + 1) * feature_count];
                    let mut logits = baselines.clone();
                    for c in 0..k {
                        for tree in &class_trees[c] {
                            logits[c] += predict_tree_contribution(tree, row, use_float);
                        }
                    }
                    softmax_in_place(&mut logits);
                    expected.extend_from_slice(&logits);
                }
                let class_qs_refs: Vec<&QuickScorerEnsemble> = class_qs.iter().collect();
                let actual = eval_dense_multiclass(
                    &class_qs_refs,
                    &baselines,
                    &data,
                    row_count,
                    feature_count,
                );
                assert_bit_exact(
                    &actual,
                    &expected,
                    &format!("multiclass float={use_float} rows={row_count}"),
                );
            }
        }
    }

    #[test]
    fn bit_exact_inf_at_lane3_and_mixed_default_left_same_feature() {
        let empty_tree = || CompactPredictorTree {
            nodes: Vec::new(),
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: NO_COMPACT_INDEX,
            tree_weight: 1.0,
        };

        let mut trees: Vec<CompactPredictorTree> =
            (0..MIN_QUICKSCORER_TREES).map(|_| empty_tree()).collect();

        // Tree 0: root on feature 0 (thr=1.0, default_left=true), left child on feature 0
        // (thr=0.0, default_left=false), right child on feature 0 (thr=2.0, default_left=true).
        // NaN goes left at root -> right at left child -> leaf 1 (0.2).
        trees[0] = CompactPredictorTree {
            nodes: vec![
                make_node(0, 1.0, 1, 2, 0.0, 0.0, true),
                make_node(0, 0.0, NO_COMPACT_INDEX, NO_COMPACT_INDEX, 0.1, 0.2, false),
                make_node(0, 2.0, NO_COMPACT_INDEX, NO_COMPACT_INDEX, 0.3, 0.4, true),
            ],
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: 0,
            tree_weight: 1.0,
        };
        // Tree 1: +inf at lane 3 on feature 0, immediately before the [NAN; 4] sentinel chunk.
        trees[1] = CompactPredictorTree {
            nodes: vec![make_node(
                0,
                f32::INFINITY,
                NO_COMPACT_INDEX,
                NO_COMPACT_INDEX,
                -0.5,
                0.7,
                false,
            )],
            categorical_bitsets: Vec::new(),
            linear_leaves: Vec::new(),
            root_index: 0,
            tree_weight: 1.0,
        };
        // Trees 2..6: four separate trees splitting on feature 1 with -inf so lane 3 holds -inf,
        // immediately before the [NAN; 4] sentinel chunk.
        for (idx, tree) in trees[2..6].iter_mut().enumerate() {
            *tree = CompactPredictorTree {
                nodes: vec![make_node(
                    1,
                    f32::NEG_INFINITY,
                    NO_COMPACT_INDEX,
                    NO_COMPACT_INDEX,
                    -0.1 * (idx as f32 + 1.0),
                    0.15 * (idx as f32 + 1.0),
                    idx % 2 == 0,
                )],
                categorical_bitsets: Vec::new(),
                linear_leaves: Vec::new(),
                root_index: 0,
                tree_weight: 1.0,
            };
        }

        let probe_vals = [
            f32::NAN,
            f32::NEG_INFINITY,
            -10.0,
            -0.0,
            0.0,
            0.5,
            1.0,
            2.0,
            3.0,
            f32::INFINITY,
        ];

        for &use_float in &[false, true] {
            let qs = QuickScorerEnsemble::try_build(&trees, 2, use_float)
                .expect("edge ensemble should be eligible");
            let blk = &qs.blocks[0];

            // Verify feature 0 slice layout: [0.0, 1.0, 2.0, +inf, NAN, NAN, NAN, NAN]
            let s0 = blk.feat_split_begin[0] as usize;
            let e0 = blk.feat_split_begin[1] as usize;
            assert_eq!(e0 - s0, 8, "feature 0 should have 4 splits + 4 sentinels");
            assert_eq!(blk.split_thr[s0 + 3], f32::INFINITY);
            assert!(blk.split_thr[s0 + 4..e0].iter().all(|v| v.is_nan()));

            // Verify feature 1 slice layout: [-inf, -inf, -inf, -inf, NAN, NAN, NAN, NAN]
            let s1 = blk.feat_split_begin[1] as usize;
            let e1 = blk.feat_split_begin[2] as usize;
            assert_eq!(e1 - s1, 8, "feature 1 should have 4 splits + 4 sentinels");
            assert_eq!(blk.split_thr[s1 + 3], f32::NEG_INFINITY);
            assert!(blk.split_thr[s1 + 4..e1].iter().all(|v| v.is_nan()));

            // Test every (f0, f1) pair across probe values (100 rows covering single/tile/remainder).
            let mut all_rows = Vec::with_capacity(probe_vals.len() * probe_vals.len() * 2);
            for &v0 in &probe_vals {
                for &v1 in &probe_vals {
                    all_rows.push(v0);
                    all_rows.push(v1);
                }
            }
            for &row_count in &[1usize, 7, 8, 9, 32, 33, 100] {
                let data = &all_rows[..row_count * 2];
                let expected = reference_predict(
                    &trees,
                    use_float,
                    0.25,
                    PostTransformKind::Identity,
                    data,
                    row_count,
                    2,
                );
                let actual = qs.eval_dense(data, row_count, 2, 0.25, PostTransformKind::Identity);
                assert_bit_exact(
                    &actual,
                    &expected,
                    &format!("inf_lane3_mixed_default_left float={use_float} rows={row_count}"),
                );
            }
        }
    }
}
