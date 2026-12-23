//! Soft (sigmoid) routing over a fitted ensemble, and a joint leaf refit.
//!
//! A numeric split `x < t` is replaced by `P(left) = sigmoid((t - x) / tau)`;
//! a row then reaches every leaf with the product of its path's branch
//! probabilities, and a tree's output is the probability-weighted sum of its
//! leaf values. Missing values and categorical splits stay hard, and a node
//! whose `1 / tau` is infinite is hard as well (exactly the predictor's
//! routing). Paths whose probability falls to `prune` or below are skipped, so
//! rows far from every threshold cost about as much as hard prediction.
//!
//! [`refit_leaf_values`] refits every leaf value of every tree jointly,
//! minimising `loss + 1/2 * sum_l penalty_l * (v_l - prior_l)^2` with L-BFGS.
//! The tree structure and thresholds are fixed.
//!
//! Leaves are numbered over global nodes in order, left side before right,
//! counting only sides whose child is not a node: the same order as
//! `numpy.nonzero(children < 0)` on the `(n_nodes, 2)` child array that the
//! Python bindings build from [`crate::TreeArrays`].

use crate::TreeArrays;
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
/// Rows handled together by the block traversal.
const BLOCK: usize = 64;

/// Scratch space for [`SoftForest::for_each_leaf_block`].
#[derive(Debug, Default)]
struct BlockScratch {
    /// The block's rows transposed, feature-major.
    xt: Vec<f32>,
    reach: Vec<f32>,
    active: Vec<bool>,
    p: Vec<f32>,
    side: [Vec<f32>; 2],
}

impl BlockScratch {
    fn ensure(&mut self, max_tree_size: usize, n_features: usize) {
        if self.active.len() < max_tree_size {
            self.active.resize(max_tree_size, false);
            self.reach.resize(max_tree_size * BLOCK, 0.0);
        }
        if self.xt.len() < n_features * BLOCK {
            self.xt.resize(n_features * BLOCK, 0.0);
        }
        if self.p.len() < BLOCK {
            self.p.resize(BLOCK, 0.0);
            self.side[0].resize(BLOCK, 0.0);
            self.side[1].resize(BLOCK, 0.0);
        }
    }
}

#[inline]
fn side_copy(reach: &mut [f32], offset: usize, values: &[f32]) {
    reach[offset..offset + values.len()].copy_from_slice(values);
}

/// Loss used by the refit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftObjective {
    /// `1/2 * w * (f - y)^2`, one output.
    Squared,
    /// Binary log-loss on a logit, one output, `y` in {0, 1}.
    Logistic,
    /// Multiclass cross-entropy on K logits, `y` = class index.
    Softmax,
}

impl SoftObjective {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "squared" => Some(Self::Squared),
            "logistic" => Some(Self::Logistic),
            "softmax" => Some(Self::Softmax),
            _ => None,
        }
    }
}

/// A fitted ensemble laid out for soft routing.
#[derive(Debug, Clone)]
pub struct SoftForest {
    use_float: bool,
    output_count: usize,
    baselines: Vec<f64>,
    feature: Vec<u32>,
    threshold: Vec<f32>,
    default_left: Vec<bool>,
    categorical: Vec<bool>,
    bitset_offsets: Vec<u32>,
    bitsets: Vec<u8>,
    /// Global child per side (`NONE` for a leaf), for the hard walk.
    children: Vec<[u32; 2]>,
    slot_leaf: Vec<[u32; 2]>,
    roots: Vec<u32>,
    leaf_output: Vec<u32>,
    initial_leaf_values: Vec<f64>,
    max_feature: usize,
    /// Split boundary per node (threshold, or threshold + 0.5 in bin space).
    boundary: Vec<f32>,
    /// Nodes in breadth-first order per tree; `tree_ranges` slices it.
    bfs_node: Vec<u32>,
    /// Child positions (local to the tree's range) or `NONE` for a leaf side.
    bfs_child: Vec<[u32; 2]>,
    tree_ranges: Vec<(u32, u32)>,
    max_tree_size: usize,
}

/// Result of [`refit_leaf_values`].
#[derive(Debug, Clone, PartialEq)]
pub struct RefitResult {
    pub leaf_values: Vec<f64>,
    pub iterations: usize,
    /// Penalised objective at the returned values.
    pub objective: f64,
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    0.5 * (1.0 + (0.5 * z).tanh())
}

impl SoftForest {
    /// Build from the predictor's flat arrays. Fails on linear leaves.
    pub fn from_tree_arrays(arrays: &TreeArrays) -> Result<Self, String> {
        if arrays.has_linear_leaf.iter().any(|&flag| flag != 0) {
            return Err("soft routing does not support linear leaves".to_string());
        }
        let n_nodes = arrays.feature_index.len();
        let n_trees = arrays.tree_root.len();
        if arrays.tree_offsets.len() != n_trees + 1 {
            return Err("tree_offsets must have one entry per tree plus one".to_string());
        }
        if arrays.tree_output.len() != n_trees {
            return Err("tree_output must have one entry per tree".to_string());
        }
        let node_lengths = [
            arrays.threshold.len(),
            arrays.left_child.len(),
            arrays.right_child.len(),
            arrays.left_value.len(),
            arrays.right_value.len(),
            arrays.default_left.len(),
            arrays.is_categorical.len(),
            arrays.has_linear_leaf.len(),
        ];
        if node_lengths.iter().any(|&len| len != n_nodes) {
            return Err("every per-node array must have one entry per node".to_string());
        }
        if arrays.is_categorical.iter().any(|&c| c != 0) {
            if arrays.bitset_offsets.len() != n_nodes + 1 {
                return Err("bitset_offsets must have one entry per node plus one".to_string());
            }
            let ordered = arrays.bitset_offsets.windows(2).all(|w| w[0] <= w[1]);
            let last = arrays.bitset_offsets.last().copied().unwrap_or(0) as usize;
            if !ordered || last > arrays.bitsets.len() {
                return Err("bitset_offsets out of range".to_string());
            }
        }
        let mut tree_of_node = vec![0_usize; n_nodes];
        let mut roots = Vec::with_capacity(n_trees);
        let mut children = vec![[NONE; 2]; n_nodes];
        for tree in 0..n_trees {
            let start = arrays.tree_offsets[tree] as usize;
            let stop = arrays.tree_offsets[tree + 1] as usize;
            if stop > n_nodes || start > stop {
                return Err("tree_offsets out of range".to_string());
            }
            let size = stop - start;
            if size == 0 {
                continue;
            }
            if arrays.tree_root[tree] as usize >= size {
                return Err("tree_root out of range".to_string());
            }
            roots.push((start + arrays.tree_root[tree] as usize) as u32);
            for node in start..stop {
                tree_of_node[node] = tree;
                for (side, local) in [arrays.left_child[node], arrays.right_child[node]]
                    .into_iter()
                    .enumerate()
                {
                    if (local as usize) < size {
                        children[node][side] = (start + local as usize) as u32;
                    }
                }
            }
        }
        let mut slot_leaf = vec![[NONE; 2]; n_nodes];
        let mut leaf_output = Vec::new();
        let mut initial_leaf_values = Vec::new();
        for node in 0..n_nodes {
            for side in 0..2 {
                if children[node][side] == NONE {
                    slot_leaf[node][side] = leaf_output.len() as u32;
                    leaf_output.push(arrays.tree_output[tree_of_node[node]]);
                    initial_leaf_values.push(f64::from(if side == 0 {
                        arrays.left_value[node]
                    } else {
                        arrays.right_value[node]
                    }));
                }
            }
        }
        // Breadth-first order per tree, so a row's reach probabilities can be
        // propagated parent -> child through one flat scratch buffer.
        let mut bfs_node = Vec::with_capacity(n_nodes);
        let mut bfs_child = Vec::with_capacity(n_nodes);
        let mut tree_ranges = Vec::with_capacity(roots.len());
        let mut max_tree_size = 0;
        let mut position = vec![NONE; n_nodes];
        for &root in &roots {
            let start = bfs_node.len();
            bfs_node.push(root);
            let mut head = start;
            while head < bfs_node.len() {
                let node = bfs_node[head] as usize;
                position[node] = (head - start) as u32;
                for &child in &children[node] {
                    if child != NONE {
                        bfs_node.push(child);
                    }
                }
                head += 1;
            }
            for pos in start..bfs_node.len() {
                let node = bfs_node[pos] as usize;
                bfs_child.push([NONE; 2]);
                for side in 0..2 {
                    let child = children[node][side];
                    if child != NONE {
                        bfs_child[pos][side] = position[child as usize];
                    }
                }
            }
            max_tree_size = max_tree_size.max(bfs_node.len() - start);
            tree_ranges.push((start as u32, bfs_node.len() as u32));
        }
        let boundary = arrays
            .threshold
            .iter()
            .map(|&t| {
                if arrays.use_float_thresholds {
                    t
                } else {
                    t + 0.5
                }
            })
            .collect();
        let output_count = arrays.output_count.max(1);
        if leaf_output.iter().any(|&out| out as usize >= output_count) {
            return Err("tree output index exceeds output_count".to_string());
        }
        Ok(Self {
            use_float: arrays.use_float_thresholds,
            output_count,
            baselines: arrays.baselines.iter().map(|&b| f64::from(b)).collect(),
            feature: arrays.feature_index.clone(),
            threshold: arrays.threshold.clone(),
            default_left: arrays.default_left.iter().map(|&d| d != 0).collect(),
            categorical: arrays.is_categorical.iter().map(|&c| c != 0).collect(),
            bitset_offsets: arrays.bitset_offsets.clone(),
            bitsets: arrays.bitsets.clone(),
            children,
            slot_leaf,
            roots,
            leaf_output,
            initial_leaf_values,
            max_feature: arrays
                .feature_index
                .iter()
                .map(|&f| f as usize)
                .max()
                .unwrap_or(0),
            boundary,
            bfs_node,
            bfs_child,
            tree_ranges,
            max_tree_size,
        })
    }

    pub fn n_nodes(&self) -> usize {
        self.feature.len()
    }

    pub fn n_leaves(&self) -> usize {
        self.leaf_output.len()
    }

    /// Trees with at least one node.
    pub fn n_trees(&self) -> usize {
        self.roots.len()
    }

    pub fn output_count(&self) -> usize {
        self.output_count
    }

    /// The boosted leaf values, in leaf order.
    pub fn initial_leaf_values(&self) -> &[f64] {
        &self.initial_leaf_values
    }

    fn check_inputs(
        &self,
        n_rows: usize,
        n_features: usize,
        rows: &[f32],
        leaf_values: &[f64],
        inv_tau: &[f32],
        prune: f64,
    ) -> Result<(), String> {
        if !(0.0..1.0).contains(&prune) {
            return Err(format!("prune must be in [0, 1), got {prune}"));
        }
        if rows.len() != n_rows.saturating_mul(n_features) {
            return Err("rows length must equal n_rows * n_features".to_string());
        }
        if self.n_nodes() > 0 && n_features <= self.max_feature {
            return Err(format!(
                "rows have {n_features} features but the trees use feature {}",
                self.max_feature
            ));
        }
        if leaf_values.len() != self.n_leaves() {
            return Err(format!(
                "expected {} leaf values, got {}",
                self.n_leaves(),
                leaf_values.len()
            ));
        }
        if inv_tau.len() != self.n_nodes() {
            return Err(format!(
                "expected {} inverse temperatures, got {}",
                self.n_nodes(),
                inv_tau.len()
            ));
        }
        Ok(())
    }

    /// Probability of going left at `node` for value `x`. With `cutoff`
    /// finite, a sigmoid argument beyond it is rounded to a hard 0/1 (the
    /// skipped side's probability is below `prune` anyway).
    #[inline]
    fn branch_left(&self, node: usize, x: f32, inv_tau: f32, cutoff: f64) -> f64 {
        if x.is_nan() {
            return if self.default_left[node] { 1.0 } else { 0.0 };
        }
        if self.categorical[node] {
            let start = self.bitset_offsets[node] as usize;
            let stop = self.bitset_offsets[node + 1] as usize;
            let cat = x as i64;
            let left = if cat < 0 {
                self.default_left[node]
            } else {
                let byte = (cat / 8) as usize;
                if start + byte < stop {
                    self.bitsets[start + byte] & (1 << (cat % 8)) != 0
                } else {
                    self.default_left[node]
                }
            };
            return if left { 1.0 } else { 0.0 };
        }
        let t = self.threshold[node];
        if inv_tau.is_infinite() {
            let left = if self.use_float { x < t } else { x <= t };
            return if left { 1.0 } else { 0.0 };
        }
        let z = (self.boundary[node] - x) * inv_tau;
        if f64::from(z) > cutoff {
            1.0
        } else if f64::from(z) < -cutoff {
            0.0
        } else {
            f64::from(1.0 / (1.0 + (-z).exp()))
        }
    }

    /// `inv_tau` permuted into breadth-first positions (see [`Self::for_each_leaf_block`]).
    fn positional_inv_tau(&self, inv_tau: &[f32]) -> Vec<f32> {
        self.bfs_node
            .iter()
            .map(|&node| inv_tau[node as usize])
            .collect()
    }

    /// Visits the leaves reached by a block of up to [`BLOCK`] rows: calls
    /// `visit(leaf, weights)` with one weight per row of the block (zero for
    /// rows that do not reach the leaf). Reach probabilities live in
    /// a node-major scratch buffer, so each node's rows are handled in one
    /// tight loop and a subtree that no row of the block reaches is skipped.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn for_each_leaf_block<F: FnMut(usize, &[f32])>(
        &self,
        rows: &[f32],
        b: usize,
        n_features: usize,
        pos_inv_tau: &[f32],
        prune: f64,
        scratch: &mut BlockScratch,
        mut visit: F,
    ) {
        let cutoff = if prune > 0.0 {
            (1.0 / prune).ln()
        } else {
            f64::INFINITY
        };
        let prune32 = prune as f32;
        scratch.ensure(self.max_tree_size, n_features);
        let BlockScratch {
            xt,
            reach,
            active,
            p,
            side,
        } = scratch;
        for j in 0..b {
            for f in 0..n_features {
                xt[f * BLOCK + j] = rows[j * n_features + f];
            }
        }
        let cutoff32 = cutoff.min(f64::from(f32::MAX)) as f32;
        for &(start, stop) in &self.tree_ranges {
            let (start, stop) = (start as usize, stop as usize);
            let size = stop - start;
            active[..size].fill(false);
            active[0] = true;
            reach[..b].fill(1.0);
            for local in 0..size {
                if !active[local] {
                    continue;
                }
                let pos = start + local;
                let node = self.bfs_node[pos] as usize;
                let feature = self.feature[node] as usize;
                let inv = pos_inv_tau[pos];
                let x = &xt[feature * BLOCK..feature * BLOCK + b];
                if !self.categorical[node] && inv.is_finite() {
                    // Plain numeric split: branch-light sigmoid over the block.
                    let bnd = self.boundary[node];
                    let dl = if self.default_left[node] { 1.0 } else { 0.0 };
                    for j in 0..b {
                        let z = (bnd - x[j]) * inv;
                        let mut pj = 1.0 / (1.0 + (-z).exp());
                        if z > cutoff32 {
                            pj = 1.0;
                        } else if z < -cutoff32 {
                            pj = 0.0;
                        }
                        if x[j].is_nan() {
                            pj = dl;
                        }
                        p[j] = pj;
                    }
                } else {
                    for j in 0..b {
                        p[j] = self.branch_left(node, x[j], inv, cutoff) as f32;
                    }
                }
                // Children come later in breadth-first order, so split there.
                let (head, tail) = reach.split_at_mut((local + 1) * BLOCK);
                let r0 = &head[local * BLOCK..local * BLOCK + b];
                #[allow(clippy::needless_range_loop)]
                for side_index in 0..2 {
                    let mut any = false;
                    for j in 0..b {
                        let prob = if side_index == 0 { p[j] } else { 1.0 - p[j] };
                        let r = r0[j] * prob;
                        let keep = r > prune32;
                        side[side_index][j] = if keep { r } else { 0.0 };
                        any |= keep;
                    }
                    if !any {
                        continue;
                    }
                    let child = self.bfs_child[pos][side_index];
                    if child == NONE {
                        visit(
                            self.slot_leaf[node][side_index] as usize,
                            &side[side_index][..b],
                        );
                    } else {
                        let child = child as usize;
                        active[child] = true;
                        side_copy(tail, (child - local - 1) * BLOCK, &side[side_index][..b]);
                    }
                }
            }
        }
    }

    /// The leaf one row reaches in each tree with hard routing (`O(depth)`
    /// per tree, unlike the soft block walk that visits every node).
    #[inline]
    fn hard_leaves<F: FnMut(usize)>(&self, row: &[f32], mut visit: F) {
        for &root in &self.roots {
            let mut node = root as usize;
            loop {
                let left = self.branch_left(
                    node,
                    row[self.feature[node] as usize],
                    f32::INFINITY,
                    f64::INFINITY,
                ) > 0.5;
                let side = usize::from(!left);
                let child = self.children[node][side];
                if child == NONE {
                    visit(self.slot_leaf[node][side] as usize);
                    break;
                }
                node = child as usize;
            }
        }
    }

    /// The leaf each row reaches in each (non-empty) tree with hard routing,
    /// row-major `n_rows x n_trees`, in the soft forest's leaf numbering.
    pub fn hard_leaf_indices(
        &self,
        rows: &[f32],
        n_rows: usize,
        n_features: usize,
    ) -> Result<Vec<u32>, String> {
        let probe = vec![0.0; self.n_leaves()];
        let hard = vec![f32::INFINITY; self.n_nodes()];
        self.check_inputs(n_rows, n_features, rows, &probe, &hard, 0.0)?;
        let n_trees = self.roots.len();
        let mut out = vec![0_u32; n_rows * n_trees];
        if n_trees == 0 {
            return Ok(out);
        }
        out.par_chunks_mut(n_trees)
            .zip(rows.par_chunks(n_features.max(1)))
            .for_each(|(leaves, row)| {
                let mut t = 0;
                self.hard_leaves(row, |leaf| {
                    leaves[t] = leaf as u32;
                    t += 1;
                });
            });
        Ok(out)
    }

    /// Raw scores, row-major `n_rows x output_count`.
    pub fn predict_raw(
        &self,
        rows: &[f32],
        n_rows: usize,
        n_features: usize,
        leaf_values: &[f64],
        inv_tau: &[f32],
        prune: f64,
    ) -> Result<Vec<f64>, String> {
        self.check_inputs(n_rows, n_features, rows, leaf_values, inv_tau, prune)?;
        let k = self.output_count;
        let mut out = vec![0.0; n_rows * k];
        if n_features == 0 {
            for chunk in out.chunks_mut(k) {
                chunk.copy_from_slice(&self.baselines[..k]);
            }
            return Ok(out);
        }
        if inv_tau.iter().all(|t| t.is_infinite()) {
            out.par_chunks_mut(k)
                .zip(rows.par_chunks(n_features))
                .for_each(|(raw, row)| {
                    raw.copy_from_slice(&self.baselines[..k]);
                    self.hard_leaves(row, |leaf| {
                        raw[self.leaf_output[leaf] as usize] += leaf_values[leaf];
                    });
                });
            return Ok(out);
        }
        let pos_inv_tau = self.positional_inv_tau(inv_tau);
        out.par_chunks_mut(k * BLOCK)
            .zip(rows.par_chunks(n_features * BLOCK))
            .for_each_init(BlockScratch::default, |scratch, (raw, block)| {
                let b = block.len() / n_features;
                for j in 0..b {
                    raw[j * k..(j + 1) * k].copy_from_slice(&self.baselines[..k]);
                }
                self.for_each_leaf_block(
                    block,
                    b,
                    n_features,
                    &pos_inv_tau,
                    prune,
                    scratch,
                    |leaf, weights| {
                        let out = self.leaf_output[leaf] as usize;
                        let value = leaf_values[leaf];
                        for (j, &w) in weights.iter().enumerate() {
                            raw[j * k + out] += f64::from(w) * value;
                        }
                    },
                );
            });
        Ok(out)
    }

    /// Summed weighted loss and its gradient with respect to the leaf values.
    #[allow(clippy::too_many_arguments)]
    pub fn loss_and_gradient(
        &self,
        rows: &[f32],
        n_rows: usize,
        n_features: usize,
        targets: &[f64],
        weights: &[f64],
        objective: SoftObjective,
        leaf_values: &[f64],
        inv_tau: &[f32],
        prune: f64,
    ) -> Result<(f64, Vec<f64>), String> {
        self.check_inputs(n_rows, n_features, rows, leaf_values, inv_tau, prune)?;
        self.check_objective(n_rows, targets, weights, objective)?;
        let k = self.output_count;
        let n_leaves = self.n_leaves();
        let chunk_rows = 4 * BLOCK;
        if inv_tau.iter().all(|t| t.is_infinite()) {
            return Ok(self.hard_loss_and_gradient(
                rows,
                n_rows,
                n_features,
                targets,
                weights,
                objective,
                leaf_values,
                chunk_rows,
            ));
        }
        let pos_inv_tau = self.positional_inv_tau(inv_tau);
        let (loss, grad) = (0..n_rows.div_ceil(chunk_rows))
            .into_par_iter()
            .map(|chunk| {
                let mut scratch = BlockScratch::default();
                let mut reached: Vec<u32> = Vec::new();
                let mut reached_weights: Vec<f32> = Vec::new();
                let mut raw = vec![0.0; k * BLOCK];
                let mut g = vec![0.0; k];
                let mut gw = vec![0.0; k * BLOCK];
                let mut grad = vec![0.0; n_leaves];
                let mut loss = 0.0;
                let chunk_start = chunk * chunk_rows;
                let chunk_stop = (chunk_start + chunk_rows).min(n_rows);
                let mut start = chunk_start;
                while start < chunk_stop {
                    let stop = (start + BLOCK).min(chunk_stop);
                    let b = stop - start;
                    let block = &rows[start * n_features..stop * n_features];
                    for j in 0..b {
                        raw[j * k..(j + 1) * k].copy_from_slice(&self.baselines[..k]);
                    }
                    // One traversal: remember each leaf's weights, then reuse them.
                    reached.clear();
                    reached_weights.clear();
                    self.for_each_leaf_block(
                        block,
                        b,
                        n_features,
                        &pos_inv_tau,
                        prune,
                        &mut scratch,
                        |leaf, weights| {
                            reached.push(leaf as u32);
                            reached_weights.extend_from_slice(weights);
                            let out = self.leaf_output[leaf] as usize;
                            let value = leaf_values[leaf];
                            for (j, &w) in weights.iter().enumerate() {
                                raw[j * k + out] += f64::from(w) * value;
                            }
                        },
                    );
                    for j in 0..b {
                        let i = start + j;
                        let w = weights[i];
                        loss += w * loss_and_raw_gradient(
                            objective,
                            &raw[j * k..(j + 1) * k],
                            targets[i],
                            &mut g,
                        );
                        for (slot, &gk) in gw[j * k..(j + 1) * k].iter_mut().zip(&g) {
                            *slot = w * gk;
                        }
                    }
                    for (index, &leaf) in reached.iter().enumerate() {
                        let leaf = leaf as usize;
                        let out = self.leaf_output[leaf] as usize;
                        let leaf_weights = &reached_weights[index * b..(index + 1) * b];
                        let mut total = 0.0;
                        for (j, &r) in leaf_weights.iter().enumerate() {
                            total += f64::from(r) * gw[j * k + out];
                        }
                        grad[leaf] += total;
                    }
                    start = stop;
                }
                (loss, grad)
            })
            .reduce(
                || (0.0, vec![0.0; n_leaves]),
                |(la, mut ga), (lb, gb)| {
                    for (a, b) in ga.iter_mut().zip(gb) {
                        *a += b;
                    }
                    (la + lb, ga)
                },
            );
        Ok((loss, grad))
    }

    /// Checks targets and weights against the objective and output count.
    fn check_objective(
        &self,
        n_rows: usize,
        targets: &[f64],
        weights: &[f64],
        objective: SoftObjective,
    ) -> Result<(), String> {
        if targets.len() != n_rows || weights.len() != n_rows {
            return Err("targets and weights must have one entry per row".to_string());
        }
        let k = self.output_count;
        match objective {
            SoftObjective::Squared | SoftObjective::Logistic if k != 1 => {
                return Err(
                    "squared and logistic objectives need a single-output model".to_string()
                );
            }
            SoftObjective::Softmax => {
                if k < 2 {
                    return Err("softmax needs a multi-output model".to_string());
                }
                if targets
                    .iter()
                    .any(|&y| !(y >= 0.0 && (y as usize) < k && y.fract() == 0.0))
                {
                    return Err(
                        "softmax targets must be class indices below output_count".to_string()
                    );
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl SoftForest {
    #[allow(clippy::too_many_arguments)]
    fn hard_loss_and_gradient(
        &self,
        rows: &[f32],
        n_rows: usize,
        n_features: usize,
        targets: &[f64],
        weights: &[f64],
        objective: SoftObjective,
        leaf_values: &[f64],
        chunk_rows: usize,
    ) -> (f64, Vec<f64>) {
        let k = self.output_count;
        let n_leaves = self.n_leaves();
        (0..n_rows.div_ceil(chunk_rows))
            .into_par_iter()
            .map(|chunk| {
                let mut leaves: Vec<u32> = Vec::with_capacity(self.roots.len());
                let mut raw = vec![0.0; k];
                let mut g = vec![0.0; k];
                let mut grad = vec![0.0; n_leaves];
                let mut loss = 0.0;
                let start = chunk * chunk_rows;
                let stop = (start + chunk_rows).min(n_rows);
                for i in start..stop {
                    let row = &rows[i * n_features..(i + 1) * n_features];
                    leaves.clear();
                    raw.copy_from_slice(&self.baselines[..k]);
                    self.hard_leaves(row, |leaf| {
                        leaves.push(leaf as u32);
                        raw[self.leaf_output[leaf] as usize] += leaf_values[leaf];
                    });
                    let w = weights[i];
                    loss += w * loss_and_raw_gradient(objective, &raw, targets[i], &mut g);
                    for &leaf in &leaves {
                        let leaf = leaf as usize;
                        grad[leaf] += w * g[self.leaf_output[leaf] as usize];
                    }
                }
                (loss, grad)
            })
            .reduce(
                || (0.0, vec![0.0; n_leaves]),
                |(la, mut ga), (lb, gb)| {
                    for (a, b) in ga.iter_mut().zip(gb) {
                        *a += b;
                    }
                    (la + lb, ga)
                },
            )
    }
}

/// The routing of a fixed set of rows through a [`SoftForest`] at fixed
/// temperatures: for each row, the leaves it reaches and with what weight.
///
/// Raw scores are linear in the leaf values (`raw = baseline + W v`), and the
/// routing does not depend on them. Building `W` once lets every L-BFGS
/// evaluation be two sparse passes instead of a fresh tree traversal with a
/// sigmoid per node. Entries keep the traversal's order; scores match
/// [`SoftForest::predict_raw`] up to rounding (single-output rows are summed
/// with four partial sums).
#[derive(Debug, Clone)]
pub struct Routing {
    n_rows: usize,
    n_leaves: usize,
    /// Rows in blocks of [`ROUTING_CHUNK_ROWS`], each stored as it was built
    /// (no concatenation, so building never holds two copies).
    chunks: Vec<RoutingChunk>,
}

#[derive(Debug, Clone)]
struct RoutingChunk {
    /// `offsets[j]..offsets[j + 1]` indexes the chunk's row `j`.
    offsets: Vec<u32>,
    leaf: Vec<u32>,
    weight: Vec<f32>,
}

const ROUTING_CHUNK_ROWS: usize = 4 * BLOCK;

/// Default cap on stored routing entries (8 bytes each, so 1 GiB).
pub const DEFAULT_MAX_ROUTING_ENTRIES: usize = 1 << 27;

impl Routing {
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Stored `(row, leaf)` entries.
    pub fn n_entries(&self) -> usize {
        self.chunks.iter().map(|c| c.leaf.len()).sum()
    }

    /// Row `i`'s leaves and weights.
    #[inline]
    fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let chunk = &self.chunks[i / ROUTING_CHUNK_ROWS];
        let j = i % ROUTING_CHUNK_ROWS;
        let (lo, hi) = (chunk.offsets[j] as usize, chunk.offsets[j + 1] as usize);
        (&chunk.leaf[lo..hi], &chunk.weight[lo..hi])
    }
}

impl SoftForest {
    /// Route `rows` once (soft where `inv_tau` is finite, hard elsewhere).
    /// Returns `Ok(None)` when more than `max_entries` entries would be
    /// needed; callers then fall back to the streaming methods.
    pub fn routing(
        &self,
        rows: &[f32],
        n_rows: usize,
        n_features: usize,
        inv_tau: &[f32],
        prune: f64,
        max_entries: usize,
    ) -> Result<Option<Routing>, String> {
        let probe = vec![0.0; self.n_leaves()];
        self.check_inputs(n_rows, n_features, rows, &probe, inv_tau, prune)?;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let used = AtomicUsize::new(0);
        let over = AtomicBool::new(false);
        let hard = inv_tau.iter().all(|t| t.is_infinite());
        let pos_inv_tau = if hard {
            Vec::new()
        } else {
            self.positional_inv_tau(inv_tau)
        };
        let chunk_rows = ROUTING_CHUNK_ROWS;
        let parts: Vec<RoutingChunk> = (0..n_rows.div_ceil(chunk_rows))
            .into_par_iter()
            .map(|chunk| {
                let start = chunk * chunk_rows;
                let stop = (start + chunk_rows).min(n_rows);
                let mut counts = Vec::with_capacity(stop - start + 1);
                counts.push(0_u32);
                let mut leaves = Vec::new();
                let mut weights = Vec::new();
                if over.load(Ordering::Relaxed) || n_features == 0 {
                    counts.resize(stop - start + 1, 0);
                    return RoutingChunk {
                        offsets: counts,
                        leaf: leaves,
                        weight: weights,
                    };
                }
                if hard {
                    for i in start..stop {
                        let row = &rows[i * n_features..(i + 1) * n_features];
                        self.hard_leaves(row, |leaf| {
                            leaves.push(leaf as u32);
                            weights.push(1.0);
                        });
                        counts.push(leaves.len() as u32);
                    }
                } else {
                    let mut scratch = BlockScratch::default();
                    let mut reached: Vec<u32> = Vec::new();
                    let mut reached_weights: Vec<f32> = Vec::new();
                    let mut block_start = start;
                    while block_start < stop {
                        let block_stop = (block_start + BLOCK).min(stop);
                        let b = block_stop - block_start;
                        reached.clear();
                        reached_weights.clear();
                        self.for_each_leaf_block(
                            &rows[block_start * n_features..block_stop * n_features],
                            b,
                            n_features,
                            &pos_inv_tau,
                            prune,
                            &mut scratch,
                            |leaf, w| {
                                reached.push(leaf as u32);
                                reached_weights.extend_from_slice(w);
                            },
                        );
                        for j in 0..b {
                            for (index, &leaf) in reached.iter().enumerate() {
                                let w = reached_weights[index * b + j];
                                if w != 0.0 {
                                    leaves.push(leaf);
                                    weights.push(w);
                                }
                            }
                            counts.push(leaves.len() as u32);
                        }
                        block_start = block_stop;
                    }
                }
                if used.fetch_add(leaves.len(), Ordering::Relaxed) + leaves.len() > max_entries {
                    over.store(true, Ordering::Relaxed);
                }
                leaves.shrink_to_fit();
                weights.shrink_to_fit();
                RoutingChunk {
                    offsets: counts,
                    leaf: leaves,
                    weight: weights,
                }
            })
            .collect();
        if over.load(Ordering::Relaxed) {
            return Ok(None);
        }
        Ok(Some(Routing {
            n_rows,
            n_leaves: self.n_leaves(),
            chunks: parts,
        }))
    }

    fn check_routing(&self, routing: &Routing, leaf_values: &[f64]) -> Result<(), String> {
        if routing.n_leaves != self.n_leaves() {
            return Err("routing was built for another forest".to_string());
        }
        if leaf_values.len() != self.n_leaves() {
            return Err(format!(
                "expected {} leaf values, got {}",
                self.n_leaves(),
                leaf_values.len()
            ));
        }
        Ok(())
    }

    #[inline]
    fn routed_raw(&self, routing: &Routing, i: usize, leaf_values: &[f64], raw: &mut [f64]) {
        let k = self.output_count;
        let (leaves, weights) = routing.row(i);
        if k == 1 {
            // Four partial sums break the add latency chain.
            let mut acc = [0.0_f64; 4];
            let mut chunks = leaves.chunks_exact(4).zip(weights.chunks_exact(4));
            for (l, w) in &mut chunks {
                for j in 0..4 {
                    acc[j] += f64::from(w[j]) * leaf_values[l[j] as usize];
                }
            }
            let tail = leaves.len() - leaves.len() % 4;
            let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            for (l, w) in leaves[tail..].iter().zip(&weights[tail..]) {
                total += f64::from(*w) * leaf_values[*l as usize];
            }
            raw[0] = self.baselines[0] + total;
            return;
        }
        raw.copy_from_slice(&self.baselines[..k]);
        for (&leaf, &w) in leaves.iter().zip(weights) {
            let leaf = leaf as usize;
            raw[self.leaf_output[leaf] as usize] += f64::from(w) * leaf_values[leaf];
        }
    }

    /// `grad[leaf] += scale[output] * weight` over row `i`'s entries.
    #[inline]
    fn routed_scatter(&self, routing: &Routing, i: usize, scale: &[f64], grad: &mut [f64]) {
        let (leaves, weights) = routing.row(i);
        if self.output_count == 1 {
            let c = scale[0];
            for (&leaf, &w) in leaves.iter().zip(weights) {
                grad[leaf as usize] += c * f64::from(w);
            }
        } else {
            for (&leaf, &w) in leaves.iter().zip(weights) {
                let leaf = leaf as usize;
                grad[leaf] += scale[self.leaf_output[leaf] as usize] * f64::from(w);
            }
        }
    }

    /// Raw scores from a stored routing ([`Self::predict_raw`] on the rows and
    /// temperatures it was built from, up to rounding).
    pub fn routed_predict_raw(
        &self,
        routing: &Routing,
        leaf_values: &[f64],
    ) -> Result<Vec<f64>, String> {
        self.check_routing(routing, leaf_values)?;
        let k = self.output_count;
        let mut out = vec![0.0; routing.n_rows * k];
        out.par_chunks_mut(k)
            .enumerate()
            .for_each(|(i, raw)| self.routed_raw(routing, i, leaf_values, raw));
        Ok(out)
    }

    /// [`Self::loss_and_gradient`] from a stored routing.
    pub fn routed_loss_and_gradient(
        &self,
        routing: &Routing,
        targets: &[f64],
        weights: &[f64],
        objective: SoftObjective,
        leaf_values: &[f64],
    ) -> Result<(f64, Vec<f64>), String> {
        self.check_routing(routing, leaf_values)?;
        self.check_objective(routing.n_rows, targets, weights, objective)?;
        Ok(self.routed_loss_and_gradient_unchecked(
            routing,
            targets,
            weights,
            objective,
            leaf_values,
        ))
    }

    /// Diagonal of the loss Hessian in the leaf values at `leaf_values`
    /// (Gauss-Newton for softmax: `p_k (1 - p_k)` per output).
    fn routed_hessian_diagonal(
        &self,
        routing: &Routing,
        weights: &[f64],
        objective: SoftObjective,
        leaf_values: &[f64],
    ) -> Vec<f64> {
        let k = self.output_count;
        let n_leaves = self.n_leaves();
        (0..routing.n_rows)
            .into_par_iter()
            .with_min_len(4 * BLOCK)
            .fold(
                || (vec![0.0; n_leaves], vec![0.0; k], vec![0.0; k]),
                |(mut diag, mut raw, mut h), i| {
                    self.routed_raw(routing, i, leaf_values, &mut raw);
                    match objective {
                        SoftObjective::Squared => h[0] = 1.0,
                        SoftObjective::Logistic => {
                            let p = sigmoid(raw[0]);
                            h[0] = p * (1.0 - p);
                        }
                        SoftObjective::Softmax => {
                            let m = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let mut total = 0.0;
                            for (hk, &rk) in h.iter_mut().zip(&raw) {
                                *hk = (rk - m).exp();
                                total += *hk;
                            }
                            for hk in h.iter_mut() {
                                let p = *hk / total;
                                *hk = p * (1.0 - p);
                            }
                        }
                    }
                    let w = weights[i];
                    let (leaves, entry_weights) = routing.row(i);
                    for (&leaf, &r) in leaves.iter().zip(entry_weights) {
                        let leaf = leaf as usize;
                        let r = f64::from(r);
                        diag[leaf] += w * r * r * h[self.leaf_output[leaf] as usize];
                    }
                    (diag, raw, h)
                },
            )
            .map(|(diag, _, _)| diag)
            .reduce(
                || vec![0.0; n_leaves],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    }

    fn routed_loss_and_gradient_unchecked(
        &self,
        routing: &Routing,
        targets: &[f64],
        weights: &[f64],
        objective: SoftObjective,
        leaf_values: &[f64],
    ) -> (f64, Vec<f64>) {
        let k = self.output_count;
        let n_leaves = self.n_leaves();
        (0..routing.n_rows)
            .into_par_iter()
            .with_min_len(4 * BLOCK)
            .fold(
                || (0.0, vec![0.0; n_leaves], vec![0.0; k], vec![0.0; k]),
                |(mut loss, mut grad, mut raw, mut g), i| {
                    self.routed_raw(routing, i, leaf_values, &mut raw);
                    let w = weights[i];
                    loss += w * loss_and_raw_gradient(objective, &raw, targets[i], &mut g);
                    for gk in g.iter_mut() {
                        *gk *= w;
                    }
                    self.routed_scatter(routing, i, &g, &mut grad);
                    (loss, grad, raw, g)
                },
            )
            .map(|(loss, grad, _, _)| (loss, grad))
            .reduce(
                || (0.0, vec![0.0; n_leaves]),
                |(la, mut ga), (lb, gb)| {
                    for (a, b) in ga.iter_mut().zip(gb) {
                        *a += b;
                    }
                    (la + lb, ga)
                },
            )
    }
}

/// Unweighted loss of one row; writes d loss / d raw into `g`.
#[inline]
fn loss_and_raw_gradient(objective: SoftObjective, raw: &[f64], y: f64, g: &mut [f64]) -> f64 {
    match objective {
        SoftObjective::Squared => {
            let r = raw[0] - y;
            g[0] = r;
            0.5 * r * r
        }
        SoftObjective::Logistic => {
            let f = raw[0];
            // softplus(f) - y * f, computed stably
            let softplus = if f > 0.0 {
                f + (-f).exp().ln_1p()
            } else {
                f.exp().ln_1p()
            };
            g[0] = sigmoid(f) - y;
            softplus - y * f
        }
        SoftObjective::Softmax => {
            let m = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            for (gk, &rk) in g.iter_mut().zip(raw) {
                *gk = (rk - m).exp();
                total += *gk;
            }
            let class = y as usize;
            for gk in g.iter_mut() {
                *gk /= total;
            }
            let loss = -(raw[class] - m - total.ln());
            g[class] -= 1.0;
            loss
        }
    }
}

/// Refit all leaf values jointly with soft (or, where `inv_tau` is infinite,
/// hard) routing: `min loss + 1/2 sum_l penalty_l (v_l - prior_l)^2`, from
/// `start` (default `prior`). The problem is convex in the leaf values, so a
/// warm start only changes how many iterations it takes.
///
/// The routing is built once and reused by every evaluation when it fits in
/// [`DEFAULT_MAX_ROUTING_ENTRIES`]; otherwise each evaluation re-traverses.
#[allow(clippy::too_many_arguments)]
pub fn refit_leaf_values(
    forest: &SoftForest,
    rows: &[f32],
    n_rows: usize,
    n_features: usize,
    targets: &[f64],
    weights: &[f64],
    objective: SoftObjective,
    inv_tau: &[f32],
    prior: &[f64],
    penalty: &[f64],
    max_iter: usize,
    prune: f64,
    start: Option<&[f64]>,
) -> Result<RefitResult, String> {
    check_refit_vectors(forest, prior, penalty, start)?;
    // Validate once; the closures below then cannot fail.
    forest.check_inputs(n_rows, n_features, rows, prior, inv_tau, prune)?;
    forest.check_objective(n_rows, targets, weights, objective)?;
    let routing = forest.routing(
        rows,
        n_rows,
        n_features,
        inv_tau,
        prune,
        DEFAULT_MAX_ROUTING_ENTRIES,
    )?;
    if let Some(routing) = routing {
        return refit_leaf_values_routed(
            forest, &routing, targets, weights, objective, prior, penalty, max_iter, start,
        );
    }
    let evaluate = |x: &[f64]| -> (f64, Vec<f64>) {
        forest
            .loss_and_gradient(
                rows, n_rows, n_features, targets, weights, objective, x, inv_tau, prune,
            )
            .expect("inputs validated")
    };
    Ok(penalised_lbfgs(
        evaluate, prior, penalty, max_iter, start, None,
    ))
}

/// [`refit_leaf_values`] on a stored [`Routing`].
#[allow(clippy::too_many_arguments)]
pub fn refit_leaf_values_routed(
    forest: &SoftForest,
    routing: &Routing,
    targets: &[f64],
    weights: &[f64],
    objective: SoftObjective,
    prior: &[f64],
    penalty: &[f64],
    max_iter: usize,
    start: Option<&[f64]>,
) -> Result<RefitResult, String> {
    check_refit_vectors(forest, prior, penalty, start)?;
    forest.check_routing(routing, prior)?;
    forest.check_objective(routing.n_rows, targets, weights, objective)?;
    let evaluate = |x: &[f64]| -> (f64, Vec<f64>) {
        forest.routed_loss_and_gradient_unchecked(routing, targets, weights, objective, x)
    };
    let x0 = start.unwrap_or(prior);
    let diag = forest.routed_hessian_diagonal(routing, weights, objective, x0);
    Ok(penalised_lbfgs(
        evaluate,
        prior,
        penalty,
        max_iter,
        start,
        Some(diag),
    ))
}

fn check_refit_vectors(
    forest: &SoftForest,
    prior: &[f64],
    penalty: &[f64],
    start: Option<&[f64]>,
) -> Result<(), String> {
    let n_leaves = forest.n_leaves();
    if prior.len() != n_leaves || penalty.len() != n_leaves {
        return Err(format!("prior and penalty must have {n_leaves} entries"));
    }
    if start.is_some_and(|x| x.len() != n_leaves || x.iter().any(|v| !v.is_finite())) {
        return Err(format!("start must have {n_leaves} finite entries"));
    }
    Ok(())
}

fn penalised_lbfgs<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    loss_and_gradient: F,
    prior: &[f64],
    penalty: &[f64],
    max_iter: usize,
    start: Option<&[f64]>,
    loss_diag: Option<Vec<f64>>,
) -> RefitResult {
    let evaluate = |x: &[f64]| -> (f64, Vec<f64>) {
        let (loss, mut grad) = loss_and_gradient(x);
        let mut penalty_term = 0.0;
        for l in 0..prior.len() {
            let d = x[l] - prior[l];
            penalty_term += 0.5 * penalty[l] * d * d;
            grad[l] += penalty[l] * d;
        }
        (loss + penalty_term, grad)
    };
    let x0 = start.unwrap_or(prior).to_vec();
    let diag = loss_diag.map(|d| {
        d.iter()
            .zip(penalty)
            .map(|(h, p)| (h + p).max(1e-12))
            .collect::<Vec<f64>>()
    });
    let (leaf_values, iterations, objective) = lbfgs(x0, max_iter, diag.as_deref(), evaluate);
    RefitResult {
        leaf_values,
        iterations,
        objective,
    }
}

/// Minimise a smooth function with L-BFGS (memory 10, backtracking Armijo
/// line search). Stops after `max_iter` iterations, when the largest gradient
/// entry falls below 1e-5, or when the relative decrease falls below ~2e-9
/// (scipy's L-BFGS-B defaults). Returns `(x, iterations, f(x))`.
fn lbfgs<F: FnMut(&[f64]) -> (f64, Vec<f64>)>(
    mut x: Vec<f64>,
    max_iter: usize,
    diag: Option<&[f64]>,
    mut evaluate: F,
) -> (Vec<f64>, usize, f64) {
    const MEMORY: usize = 10;
    const PGTOL: f64 = 1e-5;
    const FTOL: f64 = 2.220446049250313e-9;
    const C1: f64 = 1e-4;
    let n = x.len();
    let (mut f, mut g) = evaluate(&x);
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();
    let mut iterations = 0;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    while iterations < max_iter {
        if g.iter().fold(0.0_f64, |m, v| m.max(v.abs())) <= PGTOL {
            break;
        }
        // Two-loop recursion: d = -H g.
        let mut q = g.clone();
        let mut alpha = vec![0.0; s_hist.len()];
        for i in (0..s_hist.len()).rev() {
            alpha[i] = rho_hist[i] * dot(&s_hist[i], &q);
            for (qj, yj) in q.iter_mut().zip(&y_hist[i]) {
                *qj -= alpha[i] * yj;
            }
        }
        if let Some(diag) = diag {
            // Initial inverse Hessian gamma * D^-1, D the Hessian diagonal at
            // the start; gamma rescales it to the latest curvature pair.
            let gamma = match (s_hist.last(), y_hist.last()) {
                (Some(s), Some(y)) => {
                    let ydy: f64 = y.iter().zip(diag).map(|(yj, dj)| yj * yj / dj).sum();
                    dot(s, y) / ydy.max(f64::MIN_POSITIVE)
                }
                _ => 1.0,
            };
            for (qj, dj) in q.iter_mut().zip(diag) {
                *qj *= gamma / dj;
            }
        } else {
            let gamma = match (s_hist.last(), y_hist.last()) {
                (Some(s), Some(y)) => dot(s, y) / dot(y, y).max(f64::MIN_POSITIVE),
                _ => 1.0 / g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0),
            };
            for qj in q.iter_mut() {
                *qj *= gamma;
            }
        }
        for i in 0..s_hist.len() {
            let beta = rho_hist[i] * dot(&y_hist[i], &q);
            for (qj, sj) in q.iter_mut().zip(&s_hist[i]) {
                *qj += (alpha[i] - beta) * sj;
            }
        }
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut slope = dot(&g, &d);
        if slope >= 0.0 {
            // Not a descent direction: restart from steepest descent.
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            d = g.iter().map(|v| -v / norm).collect();
            slope = dot(&g, &d);
        }
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let x_new: Vec<f64> = x.iter().zip(&d).map(|(xi, di)| xi + step * di).collect();
            let (f_new, g_new) = evaluate(&x_new);
            if f_new.is_finite() && f_new <= f + C1 * step * slope {
                accepted = Some((x_new, f_new, g_new));
                break;
            }
            step *= 0.5;
        }
        iterations += 1;
        let Some((x_new, f_new, g_new)) = accepted else {
            break;
        };
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        let decrease = (f - f_new) / f.abs().max(f_new.abs()).max(1.0);
        x = x_new;
        f = f_new;
        g = g_new;
        if sy > 1e-10 * dot(&y, &y).max(f64::MIN_POSITIVE) {
            if s_hist.len() == MEMORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }
        if decrease <= FTOL {
            break;
        }
    }
    debug_assert_eq!(x.len(), n);
    (x, iterations, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Node columns of one hand-built tree: feature, threshold, left child,
    /// right child, left value, right value.
    type ToyTree = (Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>);

    /// Two depth-2 trees on two features, hand-built in TreeArrays layout.
    fn toy_arrays(output_count: usize) -> TreeArrays {
        // Tree layout (local): node 0 splits f0 < 0, children 1 (left) and
        // 2 (right) are internal on f1 < 0.5 and f1 < -0.5; all four sides
        // of nodes 1 and 2 are leaves.
        let tree = |values: [f32; 4]| {
            (
                vec![0_u32, 1, 1],
                vec![0.0_f32, 0.5, -0.5],
                vec![1_u32, 99, 99],
                vec![2_u32, 99, 99],
                vec![0.0_f32, values[0], values[2]],
                vec![0.0_f32, values[1], values[3]],
            )
        };
        let a = tree([1.0, 2.0, -1.0, 0.5]);
        let b = tree([0.3, -0.2, 0.1, 0.4]);
        let cat = |x: ToyTree, y: ToyTree| {
            (
                [x.0, y.0].concat(),
                [x.1, y.1].concat(),
                [x.2, y.2].concat(),
                [x.3, y.3].concat(),
                [x.4, y.4].concat(),
                [x.5, y.5].concat(),
            )
        };
        let (feature_index, threshold, left_child, right_child, left_value, right_value) =
            cat(a, b);
        TreeArrays {
            use_float_thresholds: true,
            output_count,
            baselines: vec![0.25; output_count],
            tree_offsets: vec![0, 3, 6],
            tree_output: vec![0, (output_count - 1) as u32],
            tree_root: vec![0, 0],
            feature_index,
            threshold,
            left_child,
            right_child,
            left_value,
            right_value,
            default_left: vec![1, 0, 1, 0, 1, 0],
            is_categorical: vec![0; 6],
            has_linear_leaf: vec![0; 6],
            bitset_offsets: vec![0; 7],
            bitsets: Vec::new(),
        }
    }

    fn toy_rows() -> (Vec<f32>, usize) {
        let rows = vec![
            -1.0,
            0.0,
            1.0,
            1.0,
            0.2,
            -1.0,
            -0.3,
            0.7,
            f32::NAN,
            0.1,
            0.5,
            f32::NAN,
            -2.0,
            2.0,
            0.05,
            -0.4,
        ];
        let n = rows.len() / 2;
        (rows, n)
    }

    fn hard_reference(forest: &SoftForest, row: &[f32]) -> f64 {
        let mut total = forest.baselines[0];
        for &root in &forest.roots {
            let mut node = root as usize;
            loop {
                let left = forest.branch_left(
                    node,
                    row[forest.feature[node] as usize],
                    f32::INFINITY,
                    f64::INFINITY,
                ) > 0.5;
                let side = usize::from(!left);
                let child = forest.children[node][side];
                if child == NONE {
                    total += forest.initial_leaf_values[forest.slot_leaf[node][side] as usize];
                    break;
                }
                node = child as usize;
            }
        }
        total
    }

    #[test]
    fn leaves_are_numbered_left_before_right_over_nodes() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        assert_eq!(forest.n_leaves(), 8);
        assert_eq!(&forest.initial_leaf_values[..4], &[1.0, 2.0, -1.0, 0.5]);
    }

    #[test]
    fn infinite_inverse_temperature_is_hard_routing() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let inv_tau = vec![f32::INFINITY; forest.n_nodes()];
        let raw = forest
            .predict_raw(&rows, n, 2, forest.initial_leaf_values(), &inv_tau, 0.0)
            .unwrap();
        for i in 0..n {
            let expected = hard_reference(&forest, &rows[2 * i..2 * i + 2]);
            assert!(
                (raw[i] - expected).abs() < 1e-12,
                "{} vs {expected}",
                raw[i]
            );
        }
        // A tiny temperature converges to the same thing.
        let sharp = vec![1e6_f32; forest.n_nodes()];
        let raw_sharp = forest
            .predict_raw(&rows, n, 2, forest.initial_leaf_values(), &sharp, 0.0)
            .unwrap();
        for (a, b) in raw.iter().zip(&raw_sharp) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn soft_weights_sum_to_one_per_tree() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let ones = vec![1.0; forest.n_leaves()];
        let inv_tau = vec![2.0_f32; forest.n_nodes()];
        let raw = forest
            .predict_raw(&rows, n, 2, &ones, &inv_tau, 0.0)
            .unwrap();
        for value in raw {
            assert!((value - (0.25 + 2.0)).abs() < 1e-6);
        }
    }

    fn check_gradient(objective: SoftObjective, output_count: usize) {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(output_count)).unwrap();
        let (rows, n) = toy_rows();
        let targets: Vec<f64> = (0..n)
            .map(|i| match objective {
                SoftObjective::Squared => i as f64 * 0.3 - 1.0,
                SoftObjective::Logistic => (i % 2) as f64,
                SoftObjective::Softmax => (i % output_count) as f64,
            })
            .collect();
        let weights: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * i as f64).collect();
        let inv_tau = vec![1.5_f32; forest.n_nodes()];
        let values: Vec<f64> = forest
            .initial_leaf_values()
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.01 * i as f64)
            .collect();
        let (_, grad) = forest
            .loss_and_gradient(
                &rows, n, 2, &targets, &weights, objective, &values, &inv_tau, 0.0,
            )
            .unwrap();
        let eps = 1e-6;
        for leaf in 0..forest.n_leaves() {
            let mut up = values.clone();
            up[leaf] += eps;
            let mut down = values.clone();
            down[leaf] -= eps;
            let f = |v: &[f64]| {
                forest
                    .loss_and_gradient(&rows, n, 2, &targets, &weights, objective, v, &inv_tau, 0.0)
                    .unwrap()
                    .0
            };
            let numeric = (f(&up) - f(&down)) / (2.0 * eps);
            assert!(
                (numeric - grad[leaf]).abs() < 1e-6 * (1.0 + numeric.abs()),
                "{objective:?} leaf {leaf}: {numeric} vs {}",
                grad[leaf]
            );
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        check_gradient(SoftObjective::Squared, 1);
        check_gradient(SoftObjective::Logistic, 1);
        check_gradient(SoftObjective::Softmax, 2);
    }

    #[test]
    fn refit_respects_the_prior_and_lowers_the_loss() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let targets: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * 2.0).collect();
        let weights = vec![1.0; n];
        let inv_tau = vec![3.0_f32; forest.n_nodes()];
        let prior = forest.initial_leaf_values().to_vec();
        let loss_at = |v: &[f64]| {
            forest
                .loss_and_gradient(
                    &rows,
                    n,
                    2,
                    &targets,
                    &weights,
                    SoftObjective::Squared,
                    v,
                    &inv_tau,
                    0.0,
                )
                .unwrap()
                .0
        };
        let stiff = refit_leaf_values(
            &forest,
            &rows,
            n,
            2,
            &targets,
            &weights,
            SoftObjective::Squared,
            &inv_tau,
            &prior,
            &vec![1e9; prior.len()],
            100,
            0.0,
            None,
        )
        .unwrap();
        for (a, b) in stiff.leaf_values.iter().zip(&prior) {
            assert!((a - b).abs() < 1e-6);
        }
        let loose = refit_leaf_values(
            &forest,
            &rows,
            n,
            2,
            &targets,
            &weights,
            SoftObjective::Squared,
            &inv_tau,
            &prior,
            &vec![1e-3; prior.len()],
            200,
            0.0,
            None,
        )
        .unwrap();
        assert!(loss_at(&loose.leaf_values) < loss_at(&prior));
        assert!(loose.iterations > 0);
    }

    #[test]
    fn rejects_mismatched_inputs() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let values = forest.initial_leaf_values().to_vec();
        let short_tau = vec![1.0_f32; 2];
        assert!(
            forest
                .predict_raw(&rows, n, 2, &values, &short_tau, 0.0)
                .is_err()
        );
        let inv_tau = vec![1.0_f32; forest.n_nodes()];
        assert!(
            forest
                .predict_raw(&rows[..4], 2, 1, &values, &inv_tau, 0.0)
                .is_err()
        );
        let targets = vec![0.0; n];
        assert!(
            forest
                .loss_and_gradient(
                    &rows,
                    n,
                    2,
                    &targets,
                    &targets,
                    SoftObjective::Softmax,
                    &values,
                    &inv_tau,
                    0.0
                )
                .is_err()
        );
        for bad_prune in [-0.1, 1.0, f64::NAN] {
            assert!(
                forest
                    .predict_raw(&rows, n, 2, &values, &inv_tau, bad_prune)
                    .is_err()
            );
        }
    }

    #[test]
    fn stored_routing_matches_streaming_passes() {
        let (rows, n) = toy_rows();
        for output_count in [1, 3] {
            let forest = SoftForest::from_tree_arrays(&toy_arrays(output_count)).unwrap();
            let values: Vec<f64> = (0..forest.n_leaves())
                .map(|l| 0.3 * l as f64 - 1.0)
                .collect();
            let targets: Vec<f64> = (0..n).map(|i| (i % output_count.max(2)) as f64).collect();
            let weights: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * i as f64).collect();
            let objective = if output_count == 1 {
                SoftObjective::Logistic
            } else {
                SoftObjective::Softmax
            };
            for tau in [f32::INFINITY, 2.0, 0.5] {
                let inv_tau = vec![tau; forest.n_nodes()];
                let routing = forest
                    .routing(&rows, n, 2, &inv_tau, 1e-7, usize::MAX)
                    .unwrap()
                    .unwrap();
                let a = forest
                    .predict_raw(&rows, n, 2, &values, &inv_tau, 1e-7)
                    .unwrap();
                let b = forest.routed_predict_raw(&routing, &values).unwrap();
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() < 1e-12 * x.abs().max(1.0));
                }
                let (la, ga) = forest
                    .loss_and_gradient(
                        &rows, n, 2, &targets, &weights, objective, &values, &inv_tau, 1e-7,
                    )
                    .unwrap();
                let (lb, gb) = forest
                    .routed_loss_and_gradient(&routing, &targets, &weights, objective, &values)
                    .unwrap();
                assert!((la - lb).abs() < 1e-9 * la.abs().max(1.0));
                for (x, y) in ga.iter().zip(&gb) {
                    assert!((x - y).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn routing_respects_the_entry_budget_and_warm_start_reaches_the_same_optimum() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let inv_tau = vec![1.0_f32; forest.n_nodes()];
        assert!(
            forest
                .routing(&rows, n, 2, &inv_tau, 0.0, 3)
                .unwrap()
                .is_none()
        );
        let targets: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let weights = vec![1.0; n];
        let prior = forest.initial_leaf_values().to_vec();
        let penalty = vec![0.5; prior.len()];
        let refit = |start: Option<&[f64]>| {
            refit_leaf_values(
                &forest,
                &rows,
                n,
                2,
                &targets,
                &weights,
                SoftObjective::Squared,
                &inv_tau,
                &prior,
                &penalty,
                500,
                0.0,
                start,
            )
            .unwrap()
        };
        let cold = refit(None);
        let warm = refit(Some(&cold.leaf_values));
        // Same optimum up to the optimiser's stopping tolerance.
        assert!(warm.iterations <= 2);
        assert!(warm.objective <= cold.objective + 1e-12);
        for (a, b) in cold.leaf_values.iter().zip(&warm.leaf_values) {
            assert!((a - b).abs() < 1e-4);
        }
        let other_start = vec![0.0; prior.len()];
        let from_zero = refit(Some(&other_start));
        for (a, b) in cold.leaf_values.iter().zip(&from_zero.leaf_values) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn hard_leaf_indices_match_hard_prediction() {
        let forest = SoftForest::from_tree_arrays(&toy_arrays(1)).unwrap();
        let (rows, n) = toy_rows();
        let values: Vec<f64> = (0..forest.n_leaves()).map(|l| l as f64).collect();
        let leaves = forest.hard_leaf_indices(&rows, n, 2).unwrap();
        let hard = vec![f32::INFINITY; forest.n_nodes()];
        let raw = forest
            .predict_raw(&rows, n, 2, &values, &hard, 0.0)
            .unwrap();
        for i in 0..n {
            let total: f64 = leaves[i * 2..(i + 1) * 2]
                .iter()
                .map(|&l| values[l as usize])
                .sum();
            assert!((raw[i] - forest.baselines[0] - total).abs() < 1e-9);
        }
    }

    #[test]
    fn rejects_malformed_tree_arrays() {
        let mut short_output = toy_arrays(1);
        short_output.tree_output.pop();
        assert!(SoftForest::from_tree_arrays(&short_output).is_err());
        let mut bad_root = toy_arrays(1);
        bad_root.tree_root[0] = 7;
        assert!(SoftForest::from_tree_arrays(&bad_root).is_err());
        let mut short_values = toy_arrays(1);
        short_values.right_value.pop();
        assert!(SoftForest::from_tree_arrays(&short_values).is_err());
        let mut bad_bitsets = toy_arrays(1);
        bad_bitsets.is_categorical[0] = 1;
        bad_bitsets.bitset_offsets = vec![0, 4];
        assert!(SoftForest::from_tree_arrays(&bad_bitsets).is_err());
    }
}
