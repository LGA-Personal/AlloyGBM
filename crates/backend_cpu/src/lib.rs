use alloygbm_core::{
    BinColumn, BinnedMatrix, Device, FeatureTile, GradientPair, HistogramBundle,
    HistogramFeatureView, NodeSlice, NodeStats, PartitionResult, SplitCandidate,
    leaf_effective_gradient,
};
use alloygbm_engine::{
    CategoricalFeatureInfo, EngineError, EngineResult, FactorSplitContext, MorphContext,
    SplitNoise, SplitSelectionOptions,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

mod arena;
mod backend_ops;
mod era_split;
mod factor_split;
mod morph;
pub use morph::{MorphGainInputs, SplitSideStats, compute_morph_gain};
mod dro_scan;
mod morph_scan;

mod pl_histogram;
pub use pl_histogram::build_linear_histograms_cpu;

mod pl;

mod quantized_hist;

mod split_helpers;
mod split_scan;

use arena::{
    BIN_HEAVY_THRESHOLD, BinAccumulator, HistogramArena, HistogramKernelPath,
    PARALLEL_TILE_WORKLOAD_THRESHOLD, SMALL_TILE_WORKLOAD_THRESHOLD, TINY_NODE_ROW_THRESHOLD,
};
use factor_split::{FactorSplitScratch, with_factor_split_scratch};
use split_helpers::{
    GainStrategy, MissingDirectionCandidate, ScalarSideStats, apply_feature_weight,
    categorical_bitset_for_prefix, categorical_bitset_for_prefix_into, feature_weight_allows_split,
    gain_materially_exceeds, goes_left_for_split, l1_threshold_gradient, split_gain_term,
};
use split_scan::with_compact_split_scan_scratch;

pub use alloygbm_core::simd;

/// Rows per chunk when reducing partition gradient statistics.
///
/// Fixed, never derived from the thread count, so the reduction order -- and
/// therefore the floating-point result -- is identical at any `n_jobs`.
pub(crate) const PARTITION_STATS_CHUNK_ROWS: usize = 4_096;

thread_local! {
    /// Per-thread reusable histogram arena to avoid repeated allocation.
    static THREAD_ARENA: RefCell<HistogramArena> = RefCell::new(HistogramArena::new(0, 0, false));
    /// Per-thread map from row to its position in the node being built; see
    /// [`RowPositions`].
    static THREAD_ROW_POSITIONS: RefCell<RowPositions> = RefCell::new(RowPositions::default());
}

/// A feature's rows outside its dominant bin are walked instead of the
/// node's rows when there are fewer than `1 / SPARSE_WALK_COST` as many: each
/// costs a membership lookup on top of the work a node row costs.
const SPARSE_WALK_COST: usize = 3;

/// Number of interleaved bin copies used by the float histogram kernel to break
/// same-bin FP store-to-load latency on large nodes.
const FLOAT_INTERLEAVE_COPIES: usize = 4;
const FLOAT_INTERLEAVE_MIN_ROWS: usize = 1_024;
const FLOAT_INTERLEAVE_MIN_ROWS_PER_BIN: usize = 32;
const FLOAT_INTERLEAVE_MAX_BINS: usize = 1_024;

/// Fixed chunking parameters for deterministic row-parallel histogram builds.
/// Chunk boundaries are independent of thread count so results are bit-identical
/// across `n_jobs`.
const ROW_PARALLEL_MIN_ROWS: usize = 16_384;
const ROW_PARALLEL_CHUNK_ROWS: usize = 8_192;
const ROW_PARALLEL_MAX_FEATURES: usize = 8;

fn experimental_float_histograms_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("ALLOYGBM_EXPERIMENT_FLOAT_HISTOGRAMS").as_deref() == Ok("1"))
}

/// Identifies one histogram build, so a thread's [`RowPositions`] knows
/// whether it already holds that node's rows. Starts at 1: 0 marks a row
/// stamped by no build.
static NODE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// What a histogram build of a matrix with dominant bins passes its kernels.
pub(crate) struct SparseNode {
    totals: BinAccumulator,
    generation: u64,
}

/// For one node: each row's position in the node's row list, or none.
/// Stamped per thread once per node build that walks sparse rows, in time
/// proportional to the node's rows; rows of earlier nodes carry an older
/// generation and read as absent.
#[derive(Default)]
struct RowPositions {
    generation: u64,
    stamps: Vec<u64>,
    positions: Vec<u32>,
}

impl RowPositions {
    fn stamp(&mut self, generation: u64, row_count: usize, rows: &[u32]) {
        if self.generation == generation && self.stamps.len() == row_count {
            return;
        }
        if self.stamps.len() != row_count {
            self.stamps.clear();
            self.stamps.resize(row_count, 0);
            self.positions.resize(row_count, 0);
        }
        for (position, &row) in rows.iter().enumerate() {
            self.stamps[row as usize] = generation;
            self.positions[row as usize] = position as u32;
        }
        self.generation = generation;
    }

    #[inline(always)]
    fn position(&self, row: u32) -> Option<usize> {
        (self.stamps[row as usize] == self.generation)
            .then(|| self.positions[row as usize] as usize)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackend;

#[derive(Clone, Copy, Default)]
struct NodeStatsAccumulator {
    grad_sum: f32,
    hess_sum: f32,
    grad_sq_sum: f32,
    row_count: usize,
}

impl NodeStatsAccumulator {
    fn add(&mut self, gradient: GradientPair) {
        self.grad_sum += gradient.grad;
        self.hess_sum += gradient.hess;
        self.grad_sq_sum += gradient.grad * gradient.grad;
        self.row_count += 1;
    }

    fn merge(&mut self, other: Self) {
        self.grad_sum += other.grad_sum;
        self.hess_sum += other.hess_sum;
        self.grad_sq_sum += other.grad_sq_sum;
        self.row_count += other.row_count;
    }

    fn into_node_stats(self, row_count: usize) -> NodeStats {
        NodeStats {
            grad_sum: self.grad_sum,
            hess_sum: self.hess_sum,
            grad_sq_sum: self.grad_sq_sum,
            row_count: row_count as u32,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ChunkStats {
    left: NodeStatsAccumulator,
    right: NodeStatsAccumulator,
}

#[derive(Clone, Copy)]
struct SplitRowLookup {
    feature_index: usize,
    column_base: usize,
    missing_bin: u16,
    use_col_major: bool,
}

impl SplitRowLookup {
    fn goes_left(self, matrix: &BinnedMatrix, row: u32, split: &SplitCandidate) -> bool {
        let row = row as usize;
        let bin = if self.use_col_major {
            matrix.col_bin(self.column_base + row)
        } else {
            matrix.row_bin(row * matrix.feature_count + self.feature_index)
        };
        goes_left_for_split(bin, self.missing_bin, split)
    }
}

/// Per-row split direction with the bin-storage dispatch hoisted out of the
/// row loop. For a u8 column the direction of every possible bin is
/// precomputed, so a row costs one table load instead of the missing /
/// categorical / threshold branches; other layouts use [`SplitRowLookup`].
// One value lives on the stack per split; boxing the table would add a
// pointer chase to every row.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
enum SplitDirection<'a> {
    U8Table {
        column: &'a [u8],
        goes_left: [bool; 256],
    },
    Lookup {
        matrix: &'a BinnedMatrix,
        split: &'a SplitCandidate,
        lookup: SplitRowLookup,
    },
}

impl<'a> SplitDirection<'a> {
    fn new(matrix: &'a BinnedMatrix, split: &'a SplitCandidate, lookup: SplitRowLookup) -> Self {
        match matrix.col_bins(lookup.feature_index) {
            Some(BinColumn::U8(column)) => {
                let mut goes_left = [false; 256];
                for (bin, left) in goes_left.iter_mut().enumerate() {
                    *left = goes_left_for_split(bin as u16, lookup.missing_bin, split);
                }
                Self::U8Table { column, goes_left }
            }
            _ => Self::Lookup {
                matrix,
                split,
                lookup,
            },
        }
    }

    #[inline]
    fn goes_left(&self, row: u32) -> bool {
        match self {
            Self::U8Table { column, goes_left } => goes_left[usize::from(column[row as usize])],
            Self::Lookup {
                matrix,
                split,
                lookup,
            } => lookup.goes_left(matrix, row, split),
        }
    }
}

impl CpuBackend {
    pub fn device(&self) -> Device {
        Device::Cpu
    }

    fn select_histogram_kernel_path(
        row_count: usize,
        tile_workload: usize,
        bin_count: usize,
    ) -> HistogramKernelPath {
        if row_count <= TINY_NODE_ROW_THRESHOLD || tile_workload <= SMALL_TILE_WORKLOAD_THRESHOLD {
            HistogramKernelPath::TinyNodeScalar
        } else if bin_count >= BIN_HEAVY_THRESHOLD {
            HistogramKernelPath::BinHeavyPerFeatureScalar
        } else {
            HistogramKernelPath::ArenaRowFirstUnrolled
        }
    }

    /// Accumulate one row's gradient into a histogram bin.
    #[inline(always)]
    fn accumulate_bin<const INCLUDE_GRAD_SQ: bool>(
        arena: &mut HistogramArena,
        target: usize,
        gradient: GradientPair,
    ) {
        arena.grad_sums[target] += gradient.grad;
        arena.hess_sums[target] += gradient.hess;
        if INCLUDE_GRAD_SQ {
            arena.grad_sq_sums.as_mut().expect("DRO arena")[target] +=
                gradient.grad * gradient.grad;
        }
        arena.counts[target] += 1;
    }

    #[inline(always)]
    fn accumulate_slot<const INCLUDE_GRAD_SQ: bool>(
        slot: &mut BinAccumulator,
        gradient: GradientPair,
    ) {
        slot.grad += gradient.grad;
        slot.hess += gradient.hess;
        if INCLUDE_GRAD_SQ {
            slot.grad_sq += gradient.grad * gradient.grad;
        }
        slot.count += 1;
    }

    /// Accumulate a node's rows of one column into the interleaved scratch.
    /// Rows are visited in node order, so the sums are bit-identical to the
    /// per-row `col_bin` path.
    #[inline(always)]
    fn accumulate_column<T: Copy + Into<usize>, const INCLUDE_GRAD_SQ: bool>(
        column: &[T],
        node_gradients: &[GradientPair],
        row_indices: &[u32],
        scratch: &mut [BinAccumulator],
        slot_cap: usize,
    ) {
        for (&row_index, &gradient) in row_indices.iter().zip(node_gradients) {
            let bin_index: usize = column[row_index as usize].into();
            Self::accumulate_slot::<INCLUDE_GRAD_SQ>(
                &mut scratch[bin_index.min(slot_cap)],
                gradient,
            );
        }
    }

    /// Accumulate into [`FLOAT_INTERLEAVE_COPIES`] copies of the feature's bins
    /// to break same-bin FP store-to-load latency, then sum copies in fixed
    /// order (`0 + 1 + 2 + 3`) into `scratch[..feature_bins]` for determinism.
    #[inline(always)]
    fn accumulate_column_interleaved<T: Copy + Into<usize>, const INCLUDE_GRAD_SQ: bool>(
        column: &[T],
        node_gradients: &[GradientPair],
        row_indices: &[u32],
        scratch: &mut [BinAccumulator],
        feature_bins: usize,
        slot_cap: usize,
    ) {
        let (copy0, rest) =
            scratch[..feature_bins * FLOAT_INTERLEAVE_COPIES].split_at_mut(feature_bins);
        let (copy1, rest) = rest.split_at_mut(feature_bins);
        let (copy2, copy3) = rest.split_at_mut(feature_bins);
        let mut rows = row_indices.chunks_exact(FLOAT_INTERLEAVE_COPIES);
        let mut grads = node_gradients.chunks_exact(FLOAT_INTERLEAVE_COPIES);
        for (r, g) in (&mut rows).zip(&mut grads) {
            let b0 = column[r[0] as usize].into().min(slot_cap);
            let b1 = column[r[1] as usize].into().min(slot_cap);
            let b2 = column[r[2] as usize].into().min(slot_cap);
            let b3 = column[r[3] as usize].into().min(slot_cap);
            Self::accumulate_slot::<INCLUDE_GRAD_SQ>(&mut copy0[b0], g[0]);
            Self::accumulate_slot::<INCLUDE_GRAD_SQ>(&mut copy1[b1], g[1]);
            Self::accumulate_slot::<INCLUDE_GRAD_SQ>(&mut copy2[b2], g[2]);
            Self::accumulate_slot::<INCLUDE_GRAD_SQ>(&mut copy3[b3], g[3]);
        }
        Self::accumulate_column::<T, INCLUDE_GRAD_SQ>(
            column,
            grads.remainder(),
            rows.remainder(),
            copy0,
            slot_cap,
        );
        for bin in 0..feature_bins {
            let dst = &mut copy0[bin];
            for src in [&copy1[bin], &copy2[bin], &copy3[bin]] {
                dst.grad += src.grad;
                dst.hess += src.hess;
                if INCLUDE_GRAD_SQ {
                    dst.grad_sq += src.grad_sq;
                }
                dst.count += src.count;
            }
        }
    }

    /// [`Self::accumulate_column`] for a feature with a dominant bin: rows in
    /// `skip_slot` are left out, so that slot stays empty here and is filled
    /// in from the node totals afterwards.
    #[inline(always)]
    fn accumulate_column_skipping<T: Copy + Into<usize>, const INCLUDE_GRAD_SQ: bool>(
        column: &[T],
        node_gradients: &[GradientPair],
        row_indices: &[u32],
        scratch: &mut [BinAccumulator],
        slot_cap: usize,
        skip_slot: usize,
    ) {
        for (&row_index, &gradient) in row_indices.iter().zip(node_gradients) {
            let bin_index: usize = column[row_index as usize].into();
            let slot = bin_index.min(slot_cap);
            if slot != skip_slot {
                Self::accumulate_slot::<INCLUDE_GRAD_SQ>(&mut scratch[slot], gradient);
            }
        }
    }

    /// Accumulate the node's rows of `other_rows` (one feature's rows outside
    /// its dominant bin), visiting each in ascending row order.
    #[inline(always)]
    fn accumulate_sparse_rows<T: Copy + Into<usize>, const INCLUDE_GRAD_SQ: bool>(
        column: &[T],
        other_rows: &[u32],
        positions: &RowPositions,
        node_gradients: &[GradientPair],
        scratch: &mut [BinAccumulator],
        slot_cap: usize,
    ) {
        for &row_index in other_rows {
            if let Some(position) = positions.position(row_index) {
                let bin_index: usize = column[row_index as usize].into();
                Self::accumulate_slot::<INCLUDE_GRAD_SQ>(
                    &mut scratch[bin_index.min(slot_cap)],
                    node_gradients[position],
                );
            }
        }
    }

    /// Fill a skipped dominant slot with the node totals less every other
    /// slot of the feature. Its count is exact; its sums carry rounding from
    /// the subtraction, and an empty slot is set to exactly zero.
    fn fill_dominant_slot<const INCLUDE_GRAD_SQ: bool>(
        scratch: &mut [BinAccumulator],
        skip_slot: usize,
        node_totals: &BinAccumulator,
    ) {
        let mut others = BinAccumulator::default();
        for (slot, value) in scratch.iter().enumerate() {
            if slot != skip_slot {
                others.grad += value.grad;
                others.hess += value.hess;
                if INCLUDE_GRAD_SQ {
                    others.grad_sq += value.grad_sq;
                }
                others.count += value.count;
            }
        }
        let count = node_totals.count - others.count;
        scratch[skip_slot] = if count == 0 {
            BinAccumulator::default()
        } else {
            BinAccumulator {
                grad: node_totals.grad - others.grad,
                hess: (node_totals.hess - others.hess).max(0.0),
                grad_sq: if INCLUDE_GRAD_SQ {
                    (node_totals.grad_sq - others.grad_sq).max(0.0)
                } else {
                    0.0
                },
                count,
            }
        };
    }

    /// `node_gradients[i]` is the gradient for `node.row_indices[i]` -- see
    /// [`gather_node_gradients`]. Reading by position keeps this loop's
    /// gradient access sequential; only the bin lookup still gathers.
    fn build_tile_histograms_per_feature<const INCLUDE_GRAD_SQ: bool>(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        start_feature: usize,
        end_feature: usize,
        sparse_node: Option<&SparseNode>,
        arena: &mut HistogramArena,
    ) {
        let dominant_bins = binned_matrix.dominant_bins();
        let row_count = binned_matrix.row_count;
        let use_col_major = binned_matrix.has_col_major();
        for feature_index in start_feature..end_feature {
            let local_feature = feature_index - start_feature;
            let base = arena.offsets[local_feature];
            let feature_bins = arena.offsets[local_feature + 1] - base;
            let slot_cap = arena.slot_caps[local_feature];

            if use_col_major {
                // Column-major: sequential bin reads — cache-friendly.
                //
                // Rows are accumulated into the arena's interleaved scratch
                // rather than straight into its grad / hess / count arrays:
                // writing those directly touches three separate cache lines
                // per row, where the scratch touches one. The fold back into
                // the arena below is O(bins), not O(rows), so it is cheap
                // beside the row loop it replaces.
                //
                // Bit-identical to accumulating in place: the arena's slice
                // for this feature is zero on entry and written exactly once,
                // and rows are summed in the same order either way.
                //
                // A compact feature clamps each bin to its missing slot, so
                // the matrix-wide missing bin lands in the feature's last
                // slot; data bins are below the cap and keep their index.
                let col_base = feature_index * row_count;
                arena.scratch[..feature_bins].fill(BinAccumulator::default());
                let skip_slot = sparse_node.and_then(|sparse| {
                    let dominant = dominant_bins.get(feature_index).copied().flatten()?;
                    Some((usize::from(dominant).min(slot_cap), &sparse.totals))
                });
                // When the feature has far fewer rows outside its dominant bin
                // than the node has rows, walk those rows instead and keep the
                // ones in the node.
                let sparse_walk = match (sparse_node, skip_slot) {
                    (Some(sparse), Some(_)) => {
                        let other_rows = binned_matrix.non_dominant_rows(feature_index);
                        (other_rows.len().saturating_mul(SPARSE_WALK_COST) < node.row_indices.len())
                            .then_some((sparse.generation, other_rows))
                    }
                    _ => None,
                };
                if let (Some((generation, other_rows)), Some((skip_slot, totals))) =
                    (sparse_walk, skip_slot)
                {
                    THREAD_ROW_POSITIONS.with(|cell| {
                        let mut positions = cell.borrow_mut();
                        positions.stamp(generation, row_count, &node.row_indices);
                        match binned_matrix.col_bins(feature_index) {
                            Some(BinColumn::U8(column)) => {
                                Self::accumulate_sparse_rows::<u8, INCLUDE_GRAD_SQ>(
                                    column,
                                    other_rows,
                                    &positions,
                                    node_gradients,
                                    &mut arena.scratch,
                                    slot_cap,
                                )
                            }
                            Some(BinColumn::U16(column)) => {
                                Self::accumulate_sparse_rows::<u16, INCLUDE_GRAD_SQ>(
                                    column,
                                    other_rows,
                                    &positions,
                                    node_gradients,
                                    &mut arena.scratch,
                                    slot_cap,
                                )
                            }
                            None => unreachable!("non-dominant rows require column-major bins"),
                        }
                    });
                    Self::fill_dominant_slot::<INCLUDE_GRAD_SQ>(
                        &mut arena.scratch[..feature_bins],
                        skip_slot,
                        totals,
                    );
                } else {
                    // Dispatch on the storage width once per column rather than
                    // once per row.
                    match (binned_matrix.col_bins(feature_index), skip_slot) {
                        (Some(BinColumn::U8(column)), Some((skip_slot, totals))) => {
                            Self::accumulate_column_skipping::<u8, INCLUDE_GRAD_SQ>(
                                column,
                                node_gradients,
                                &node.row_indices,
                                &mut arena.scratch,
                                slot_cap,
                                skip_slot,
                            );
                            Self::fill_dominant_slot::<INCLUDE_GRAD_SQ>(
                                &mut arena.scratch[..feature_bins],
                                skip_slot,
                                totals,
                            );
                        }
                        (Some(BinColumn::U16(column)), Some((skip_slot, totals))) => {
                            Self::accumulate_column_skipping::<u16, INCLUDE_GRAD_SQ>(
                                column,
                                node_gradients,
                                &node.row_indices,
                                &mut arena.scratch,
                                slot_cap,
                                skip_slot,
                            );
                            Self::fill_dominant_slot::<INCLUDE_GRAD_SQ>(
                                &mut arena.scratch[..feature_bins],
                                skip_slot,
                                totals,
                            );
                        }
                        (Some(BinColumn::U8(column)), None) => {
                            if experimental_float_histograms_enabled()
                                && node.row_indices.len() >= FLOAT_INTERLEAVE_MIN_ROWS
                                && node.row_indices.len()
                                    >= feature_bins * FLOAT_INTERLEAVE_MIN_ROWS_PER_BIN
                                && feature_bins <= FLOAT_INTERLEAVE_MAX_BINS
                            {
                                let needed = feature_bins * FLOAT_INTERLEAVE_COPIES;
                                if arena.scratch.len() < needed {
                                    arena.scratch.resize(needed, BinAccumulator::default());
                                }
                                arena.scratch[feature_bins..needed].fill(BinAccumulator::default());
                                Self::accumulate_column_interleaved::<u8, INCLUDE_GRAD_SQ>(
                                    column,
                                    node_gradients,
                                    &node.row_indices,
                                    &mut arena.scratch,
                                    feature_bins,
                                    slot_cap,
                                );
                            } else {
                                Self::accumulate_column::<u8, INCLUDE_GRAD_SQ>(
                                    column,
                                    node_gradients,
                                    &node.row_indices,
                                    &mut arena.scratch,
                                    slot_cap,
                                );
                            }
                        }
                        (Some(BinColumn::U16(column)), None) => {
                            if experimental_float_histograms_enabled()
                                && node.row_indices.len() >= FLOAT_INTERLEAVE_MIN_ROWS
                                && node.row_indices.len()
                                    >= feature_bins * FLOAT_INTERLEAVE_MIN_ROWS_PER_BIN
                                && feature_bins <= FLOAT_INTERLEAVE_MAX_BINS
                            {
                                let needed = feature_bins * FLOAT_INTERLEAVE_COPIES;
                                if arena.scratch.len() < needed {
                                    arena.scratch.resize(needed, BinAccumulator::default());
                                }
                                arena.scratch[feature_bins..needed].fill(BinAccumulator::default());
                                Self::accumulate_column_interleaved::<u16, INCLUDE_GRAD_SQ>(
                                    column,
                                    node_gradients,
                                    &node.row_indices,
                                    &mut arena.scratch,
                                    feature_bins,
                                    slot_cap,
                                );
                            } else {
                                Self::accumulate_column::<u16, INCLUDE_GRAD_SQ>(
                                    column,
                                    node_gradients,
                                    &node.row_indices,
                                    &mut arena.scratch,
                                    slot_cap,
                                );
                            }
                        }
                        (None, _) => {
                            for (position, &row_index) in node.row_indices.iter().enumerate() {
                                let bin_index =
                                    binned_matrix.col_bin(col_base + row_index as usize) as usize;
                                Self::accumulate_slot::<INCLUDE_GRAD_SQ>(
                                    &mut arena.scratch[bin_index.min(slot_cap)],
                                    node_gradients[position],
                                );
                            }
                        }
                    }
                }
                for bin_index in 0..feature_bins {
                    let slot = arena.scratch[bin_index];
                    let target = base + bin_index;
                    arena.grad_sums[target] += slot.grad;
                    arena.hess_sums[target] += slot.hess;
                    if INCLUDE_GRAD_SQ {
                        arena.grad_sq_sums.as_mut().expect("DRO arena")[target] += slot.grad_sq;
                    }
                    arena.counts[target] += slot.count;
                }
            } else {
                for (position, &row_index) in node.row_indices.iter().enumerate() {
                    let cell_index =
                        row_index as usize * binned_matrix.feature_count + feature_index;
                    let bin_index = binned_matrix.row_bin(cell_index) as usize;
                    Self::accumulate_bin::<INCLUDE_GRAD_SQ>(
                        arena,
                        base + bin_index.min(slot_cap),
                        node_gradients[position],
                    );
                }
            }
        }
    }

    #[cfg(test)]
    fn build_tile_histograms_row_first(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        start_feature: usize,
        end_feature: usize,
        arena: &mut HistogramArena,
    ) {
        let tile_feature_count = end_feature - start_feature;

        for &row_index in &node.row_indices {
            let row_index = row_index as usize;
            let row_base = row_index * binned_matrix.feature_count + start_feature;
            let gradient = gradients[row_index];
            for local_feature_index in 0..tile_feature_count {
                let bin_index = binned_matrix.row_bin(row_base + local_feature_index) as usize;
                let flat_index = arena.slot(local_feature_index, bin_index);
                arena.grad_sums[flat_index] += gradient.grad;
                arena.hess_sums[flat_index] += gradient.hess;
                arena.grad_sq_sums.as_mut().expect("DRO arena")[flat_index] +=
                    gradient.grad * gradient.grad;
                arena.counts[flat_index] += 1;
            }
        }
    }

    pub(crate) fn should_parallelize_tiles(
        feature_tile_count: usize,
        row_count: usize,
        selected_feature_count: usize,
    ) -> bool {
        feature_tile_count > 1
            && row_count.saturating_mul(selected_feature_count) >= PARALLEL_TILE_WORKLOAD_THRESHOLD
            && rayon::current_num_threads() > 1
    }

    fn split_row_lookup(
        binned_matrix: &BinnedMatrix,
        gradients: Option<&[GradientPair]>,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<SplitRowLookup> {
        node.validate_bounds(binned_matrix.row_count)?;
        if let Some(gradients) = gradients
            && gradients.len() != binned_matrix.row_count
        {
            return Err(EngineError::ContractViolation(format!(
                "gradients length {} does not match row_count {}",
                gradients.len(),
                binned_matrix.row_count
            )));
        }
        if split.feature_index as usize >= binned_matrix.feature_count {
            return Err(EngineError::ContractViolation(format!(
                "split feature_index {} exceeds feature_count {}",
                split.feature_index, binned_matrix.feature_count
            )));
        }

        let feature_index = split.feature_index as usize;
        Ok(SplitRowLookup {
            feature_index,
            column_base: feature_index * binned_matrix.row_count,
            missing_bin: binned_matrix.missing_bin(),
            use_col_major: binned_matrix.has_col_major(),
        })
    }

    fn build_feature_histograms_for_tile(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        tile: &FeatureTile,
        bin_count: usize,
        include_grad_sq: bool,
        sparse_node: Option<&SparseNode>,
    ) -> EngineResult<HistogramBundle> {
        Self::build_tile_then(
            binned_matrix,
            node_gradients,
            node,
            tile,
            bin_count,
            include_grad_sq,
            sparse_node,
            |arena, start_feature| {
                arena
                    .to_bundle(node.node_id, start_feature)
                    .map_err(EngineError::from)
            },
        )
    }

    /// Build one tile's histograms in this thread's arena, then hand the
    /// arena and the tile's first feature to `finish`.
    #[allow(clippy::too_many_arguments)]
    fn build_tile_then<R>(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        tile: &FeatureTile,
        bin_count: usize,
        include_grad_sq: bool,
        sparse_node: Option<&SparseNode>,
        finish: impl FnOnce(&HistogramArena, usize) -> EngineResult<R>,
    ) -> EngineResult<R> {
        if binned_matrix.feature_bundle_map().is_some() {
            return Self::build_bundled_tile_then(
                binned_matrix,
                node_gradients,
                node,
                tile,
                bin_count,
                include_grad_sq,
                finish,
            );
        }
        let feature_count = binned_matrix.feature_count;
        if tile.end_feature as usize > feature_count {
            return Err(EngineError::ContractViolation(format!(
                "feature tile end {} exceeds feature_count {}",
                tile.end_feature, feature_count
            )));
        }

        let start_feature = tile.start_feature as usize;
        let end_feature = tile.end_feature as usize;
        let tile_feature_count = end_feature - start_feature;
        let tile_workload = node.row_indices.len().saturating_mul(tile_feature_count);
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            match binned_matrix.compact_histogram_layout() {
                Some(layout) => arena.resize_for_compact_tile(
                    layout,
                    start_feature,
                    end_feature,
                    include_grad_sq,
                ),
                None => arena.resize_for_tile(tile_feature_count, bin_count, include_grad_sq),
            }
            let use_per_feature = matches!(
                Self::select_histogram_kernel_path(
                    node.row_indices.len(),
                    tile_workload,
                    bin_count
                ),
                HistogramKernelPath::TinyNodeScalar | HistogramKernelPath::BinHeavyPerFeatureScalar
            ) || binned_matrix.has_col_major();
            match (use_per_feature, include_grad_sq) {
                (true, false) => Self::build_tile_histograms_per_feature::<false>(
                    binned_matrix,
                    node_gradients,
                    node,
                    start_feature,
                    end_feature,
                    sparse_node,
                    &mut arena,
                ),
                (true, true) => Self::build_tile_histograms_per_feature::<true>(
                    binned_matrix,
                    node_gradients,
                    node,
                    start_feature,
                    end_feature,
                    sparse_node,
                    &mut arena,
                ),
                (false, false) => Self::build_tile_histograms_row_first_unrolled::<false>(
                    binned_matrix,
                    node_gradients,
                    node,
                    start_feature,
                    end_feature,
                    &mut arena,
                ),
                (false, true) => Self::build_tile_histograms_row_first_unrolled::<true>(
                    binned_matrix,
                    node_gradients,
                    node,
                    start_feature,
                    end_feature,
                    &mut arena,
                ),
            }
            finish(&arena, start_feature)
        })
    }

    /// `node_gradients[i]` is the gradient for `node.row_indices[i]` -- see
    /// [`gather_node_gradients`].
    #[cfg(test)]
    pub(crate) fn build_feature_histograms_for_bundled_tile(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        tile: &FeatureTile,
        bin_count: usize,
        include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        Self::build_bundled_tile_then(
            binned_matrix,
            node_gradients,
            node,
            tile,
            bin_count,
            include_grad_sq,
            |arena, start_feature| {
                arena
                    .to_bundle(node.node_id, start_feature)
                    .map_err(EngineError::from)
            },
        )
    }

    fn build_bundled_tile_then<R>(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        tile: &FeatureTile,
        bin_count: usize,
        include_grad_sq: bool,
        finish: impl FnOnce(&HistogramArena, usize) -> EngineResult<R>,
    ) -> EngineResult<R> {
        let map = binned_matrix.feature_bundle_map().ok_or_else(|| {
            EngineError::ContractViolation(
                "bundled histogram kernel requires a feature bundle map".to_string(),
            )
        })?;
        let start_feature = tile.start_feature as usize;
        let end_feature = tile.end_feature as usize;
        if end_feature > binned_matrix.feature_count {
            return Err(EngineError::ContractViolation(format!(
                "feature tile end {} exceeds feature_count {}",
                tile.end_feature, binned_matrix.feature_count
            )));
        }
        let mut storage_groups = BTreeMap::new();
        for feature in start_feature..end_feature {
            let assignment = map.assignment(feature).ok_or_else(|| {
                EngineError::ContractViolation(format!(
                    "feature bundle map is missing feature {feature}"
                ))
            })?;
            storage_groups
                .entry(assignment.storage_feature)
                .or_insert_with(Vec::new)
                .push((feature - start_feature, assignment));
        }

        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.resize_for_tile(end_feature - start_feature, bin_count, include_grad_sq);
            for (storage_feature, assignments) in storage_groups {
                for (position, &row_index) in node.row_indices.iter().enumerate() {
                    let row_index = row_index as usize;
                    let storage_bin = binned_matrix.storage_col_bin(storage_feature, row_index);
                    let gradient = node_gradients[position];
                    for &(local_feature, assignment) in &assignments {
                        let bin = assignment.decode(
                            storage_bin,
                            binned_matrix.nan_bin_index,
                            binned_matrix.missing_bin(),
                        );
                        let target = arena.slot(local_feature, usize::from(bin));
                        arena.grad_sums[target] += gradient.grad;
                        arena.hess_sums[target] += gradient.hess;
                        if include_grad_sq {
                            arena.grad_sq_sums.as_mut().expect("DRO arena")[target] +=
                                gradient.grad * gradient.grad;
                        }
                        arena.counts[target] += 1;
                    }
                }
            }
            finish(&arena, start_feature)
        })
    }

    /// Gather a node's gradients into the order of its row list.
    ///
    /// The histogram kernels need one gradient per (feature, row). Reading
    /// them straight out of the full `gradients` array repeats the same
    /// scattered gather once per feature -- 40 sparse passes over the gradient
    /// array for a 40-feature fit. It gets worse with depth: a node deep in
    /// the tree holds rows spread thinly across the whole range, so most of
    /// each 64-byte cache line fetched is discarded, and every feature pays
    /// that cost again.
    ///
    /// Gathering once into a compact buffer turns those F sparse passes into
    /// one sparse pass plus F sequential ones. This is the same trick as
    /// LightGBM's ordered gradients.
    ///
    /// Accumulation order is untouched -- position `i` still corresponds to
    /// `row_indices[i]`, and bins are visited in the same sequence -- so the
    /// histograms are bit-identical to reading through the row index.
    fn gather_node_gradients(gradients: &[GradientPair], row_indices: &[u32]) -> Vec<GradientPair> {
        row_indices
            .iter()
            .map(|&row_index| gradients[row_index as usize])
            .collect()
    }

    pub(crate) fn build_histograms_internal(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        parallel_tiles: bool,
        allow_parallel_rows: bool,
        include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        if gradients.len() != binned_matrix.row_count {
            return Err(EngineError::ContractViolation(format!(
                "gradients length {} does not match row_count {}",
                gradients.len(),
                binned_matrix.row_count
            )));
        }
        if feature_tiles.is_empty() {
            return Err(EngineError::ContractViolation(
                "feature_tiles cannot be empty".to_string(),
            ));
        }
        node.validate_bounds(binned_matrix.row_count)?;

        // Gathered once per node and shared by every tile, so the cost is paid
        // once instead of once per feature.
        let node_gradients = Self::gather_node_gradients(gradients, &node.row_indices);
        Self::build_histograms_from_node_gradients(
            binned_matrix,
            &node_gradients,
            node,
            feature_tiles,
            parallel_tiles,
            allow_parallel_rows,
            include_grad_sq,
        )
    }

    /// [`Self::build_histograms_internal`] after the gather:
    /// `node_gradients[i]` is the gradient for `node.row_indices[i]`.
    pub(crate) fn build_histograms_from_node_gradients(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        parallel_tiles: bool,
        allow_parallel_rows: bool,
        include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        let bin_count = binned_matrix.max_bin as usize + 1;
        // Node totals let the kernel skip each sparse feature's dominant bin
        // and fill it in afterwards; only computed when some feature has one.
        let sparse_node = binned_matrix
            .dominant_bins()
            .iter()
            .any(Option::is_some)
            .then(|| {
                let mut totals = BinAccumulator::default();
                for &gradient in node_gradients {
                    Self::accumulate_slot::<true>(&mut totals, gradient);
                }
                SparseNode {
                    totals,
                    generation: NODE_GENERATION.fetch_add(1, Ordering::Relaxed),
                }
            });
        let sparse_node = sparse_node.as_ref();
        let total_bins = Self::node_bundle_bins(binned_matrix, feature_tiles, bin_count);

        // Deterministic fixed-chunk row splitting for large dense col-major nodes.
        // The same chunk boundaries and chunk reduction order are used whether
        // executing in parallel or sequentially, so histograms are bit-identical
        // across n_jobs and tile counts.
        let selected_features: usize = feature_tiles
            .iter()
            .map(|tile| (tile.end_feature - tile.start_feature) as usize)
            .sum();
        let use_row_chunks = experimental_float_histograms_enabled()
            && node.row_indices.len() >= ROW_PARALLEL_MIN_ROWS
            && (selected_features <= ROW_PARALLEL_MAX_FEATURES || bin_count > 256)
            && binned_matrix.feature_bundle_map().is_none()
            && binned_matrix.has_col_major()
            && sparse_node.is_none();
        if use_row_chunks {
            let num_threads = rayon::current_num_threads();
            let parallel_rows =
                allow_parallel_rows && num_threads > 1 && feature_tiles.len() < num_threads;
            let row_chunks: Vec<(&[u32], &[GradientPair])> = node
                .row_indices
                .chunks(ROW_PARALLEL_CHUNK_ROWS)
                .zip(node_gradients.chunks(ROW_PARALLEL_CHUNK_ROWS))
                .collect();
            if parallel_rows {
                let mut chunk_bundles = row_chunks
                    .par_iter()
                    .map(|&(chunk_rows, chunk_grads)| {
                        let chunk_node = NodeSlice {
                            node_id: node.node_id,
                            row_indices: chunk_rows.to_vec(),
                        };
                        let mut bundle: Option<HistogramBundle> = None;
                        for tile in feature_tiles {
                            Self::build_tile_then(
                                binned_matrix,
                                chunk_grads,
                                &chunk_node,
                                tile,
                                bin_count,
                                include_grad_sq,
                                None,
                                |arena, start_feature| {
                                    match &mut bundle {
                                        Some(existing) => {
                                            arena.append_onto(existing, start_feature)?
                                        }
                                        None => {
                                            let mut created =
                                                arena.to_bundle(node.node_id, start_feature)?;
                                            created.reserve_bins(
                                                total_bins
                                                    .saturating_sub(created.total_bin_count()),
                                            );
                                            bundle = Some(created);
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                        }
                        Ok(bundle.expect("feature tiles are non-empty"))
                    })
                    .collect::<EngineResult<Vec<_>>>()?;
                let mut acc = chunk_bundles
                    .drain(..1)
                    .next()
                    .expect("row chunks are non-empty");
                for chunk in &chunk_bundles {
                    acc.add_in_place(chunk).map_err(EngineError::from)?;
                }
                return Ok(acc);
            }
            let build_tile_chunked = |tile: &FeatureTile| -> EngineResult<HistogramBundle> {
                let mut acc: Option<HistogramBundle> = None;
                for &(chunk_rows, chunk_grads) in &row_chunks {
                    let chunk_node = NodeSlice {
                        node_id: node.node_id,
                        row_indices: chunk_rows.to_vec(),
                    };
                    let chunk_bundle = Self::build_feature_histograms_for_tile(
                        binned_matrix,
                        chunk_grads,
                        &chunk_node,
                        tile,
                        bin_count,
                        include_grad_sq,
                        None,
                    )?;
                    match &mut acc {
                        Some(existing) => existing
                            .add_in_place(&chunk_bundle)
                            .map_err(EngineError::from)?,
                        None => acc = Some(chunk_bundle),
                    }
                }
                Ok(acc.expect("row chunks are non-empty"))
            };
            let mut per_tile_histograms = if parallel_tiles {
                feature_tiles
                    .par_iter()
                    .map(build_tile_chunked)
                    .collect::<Vec<_>>()
            } else {
                feature_tiles
                    .iter()
                    .map(build_tile_chunked)
                    .collect::<Vec<_>>()
            };
            let mut histograms = per_tile_histograms
                .drain(..1)
                .next()
                .expect("feature tiles are non-empty")?;
            histograms.reserve_bins(total_bins.saturating_sub(histograms.total_bin_count()));
            for tile_histograms in per_tile_histograms {
                histograms
                    .append(tile_histograms?)
                    .map_err(EngineError::from)?;
            }
            return Ok(histograms);
        }

        if parallel_tiles {
            let mut per_tile_histograms = feature_tiles
                .par_iter()
                .map(|tile| {
                    Self::build_feature_histograms_for_tile(
                        binned_matrix,
                        node_gradients,
                        node,
                        tile,
                        bin_count,
                        include_grad_sq,
                        sparse_node,
                    )
                })
                .collect::<Vec<_>>();
            let mut histograms = per_tile_histograms
                .drain(..1)
                .next()
                .expect("feature tiles are non-empty")?;
            histograms.reserve_bins(total_bins.saturating_sub(histograms.total_bin_count()));
            for tile_histograms in per_tile_histograms {
                histograms
                    .append(tile_histograms?)
                    .map_err(EngineError::from)?;
            }
            return Ok(histograms);
        }
        // Serially, each tile's arena is copied straight into the bundle.
        let mut histograms: Option<HistogramBundle> = None;
        for tile in feature_tiles {
            Self::build_tile_then(
                binned_matrix,
                node_gradients,
                node,
                tile,
                bin_count,
                include_grad_sq,
                sparse_node,
                |arena, start_feature| {
                    match &mut histograms {
                        Some(bundle) => arena.append_onto(bundle, start_feature)?,
                        None => {
                            let mut bundle = arena.to_bundle(node.node_id, start_feature)?;
                            bundle
                                .reserve_bins(total_bins.saturating_sub(bundle.total_bin_count()));
                            histograms = Some(bundle);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        Ok(histograms.expect("feature tiles are non-empty"))
    }

    /// Bins in a node's whole bundle. Every tile lands in one bundle sized
    /// for the whole node up front, so appending tiles never reallocates or
    /// copies earlier tiles.
    pub(crate) fn node_bundle_bins(
        binned_matrix: &BinnedMatrix,
        feature_tiles: &[FeatureTile],
        bin_count: usize,
    ) -> usize {
        match binned_matrix.compact_histogram_layout() {
            Some(layout) if binned_matrix.feature_bundle_map().is_none() => feature_tiles
                .iter()
                .flat_map(|tile| tile.start_feature as usize..tile.end_feature as usize)
                .map(|feature| usize::from(layout.data_bins[feature]) + 1)
                .sum(),
            _ => feature_tiles
                .iter()
                .map(|tile| (tile.end_feature - tile.start_feature) as usize * bin_count)
                .sum::<usize>(),
        }
    }

    /// `node_gradients[i]` is the gradient for `node.row_indices[i]` -- see
    /// [`gather_node_gradients`].
    fn build_tile_histograms_row_first_unrolled<const INCLUDE_GRAD_SQ: bool>(
        binned_matrix: &BinnedMatrix,
        node_gradients: &[GradientPair],
        node: &NodeSlice,
        start_feature: usize,
        end_feature: usize,
        arena: &mut HistogramArena,
    ) {
        let tile_feature_count = end_feature - start_feature;
        let feature_count = binned_matrix.feature_count;

        // Process rows in 8-wide chunks to improve instruction-level parallelism.
        let mut row_chunks = node.row_indices.chunks_exact(8);
        let mut position = 0usize;
        for row_chunk in &mut row_chunks {
            let row0 = row_chunk[0] as usize;
            let row1 = row_chunk[1] as usize;
            let row2 = row_chunk[2] as usize;
            let row3 = row_chunk[3] as usize;
            let row4 = row_chunk[4] as usize;
            let row5 = row_chunk[5] as usize;
            let row6 = row_chunk[6] as usize;
            let row7 = row_chunk[7] as usize;

            let gradient0 = node_gradients[position];
            let gradient1 = node_gradients[position + 1];
            let gradient2 = node_gradients[position + 2];
            let gradient3 = node_gradients[position + 3];
            let gradient4 = node_gradients[position + 4];
            let gradient5 = node_gradients[position + 5];
            let gradient6 = node_gradients[position + 6];
            let gradient7 = node_gradients[position + 7];

            let row_base0 = row0 * feature_count + start_feature;
            let row_base1 = row1 * feature_count + start_feature;
            let row_base2 = row2 * feature_count + start_feature;
            let row_base3 = row3 * feature_count + start_feature;
            let row_base4 = row4 * feature_count + start_feature;
            let row_base5 = row5 * feature_count + start_feature;
            let row_base6 = row6 * feature_count + start_feature;
            let row_base7 = row7 * feature_count + start_feature;

            for local_feature_index in 0..tile_feature_count {
                let base = arena.offsets[local_feature_index];
                let cap = arena.slot_caps[local_feature_index];
                let bin_at = |row_base: usize| -> usize {
                    (binned_matrix.row_bin(row_base + local_feature_index) as usize).min(cap)
                };

                let idx0 = base + bin_at(row_base0);
                let idx1 = base + bin_at(row_base1);
                let idx2 = base + bin_at(row_base2);
                let idx3 = base + bin_at(row_base3);
                let idx4 = base + bin_at(row_base4);
                let idx5 = base + bin_at(row_base5);
                let idx6 = base + bin_at(row_base6);
                let idx7 = base + bin_at(row_base7);

                arena.grad_sums[idx0] += gradient0.grad;
                arena.hess_sums[idx0] += gradient0.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx0] +=
                        gradient0.grad * gradient0.grad;
                }
                arena.counts[idx0] += 1;

                arena.grad_sums[idx1] += gradient1.grad;
                arena.hess_sums[idx1] += gradient1.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx1] +=
                        gradient1.grad * gradient1.grad;
                }
                arena.counts[idx1] += 1;

                arena.grad_sums[idx2] += gradient2.grad;
                arena.hess_sums[idx2] += gradient2.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx2] +=
                        gradient2.grad * gradient2.grad;
                }
                arena.counts[idx2] += 1;

                arena.grad_sums[idx3] += gradient3.grad;
                arena.hess_sums[idx3] += gradient3.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx3] +=
                        gradient3.grad * gradient3.grad;
                }
                arena.counts[idx3] += 1;

                arena.grad_sums[idx4] += gradient4.grad;
                arena.hess_sums[idx4] += gradient4.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx4] +=
                        gradient4.grad * gradient4.grad;
                }
                arena.counts[idx4] += 1;

                arena.grad_sums[idx5] += gradient5.grad;
                arena.hess_sums[idx5] += gradient5.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx5] +=
                        gradient5.grad * gradient5.grad;
                }
                arena.counts[idx5] += 1;

                arena.grad_sums[idx6] += gradient6.grad;
                arena.hess_sums[idx6] += gradient6.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx6] +=
                        gradient6.grad * gradient6.grad;
                }
                arena.counts[idx6] += 1;

                arena.grad_sums[idx7] += gradient7.grad;
                arena.hess_sums[idx7] += gradient7.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[idx7] +=
                        gradient7.grad * gradient7.grad;
                }
                arena.counts[idx7] += 1;
            }
            position += 8;
        }

        for (offset, &row_index) in row_chunks.remainder().iter().enumerate() {
            let row_index = row_index as usize;
            let row_base = row_index * feature_count + start_feature;
            let gradient = node_gradients[position + offset];
            for local_feature_index in 0..tile_feature_count {
                let bin_index = binned_matrix.row_bin(row_base + local_feature_index) as usize;
                let flat_index = arena.slot(local_feature_index, bin_index);
                arena.grad_sums[flat_index] += gradient.grad;
                arena.hess_sums[flat_index] += gradient.hess;
                if INCLUDE_GRAD_SQ {
                    arena.grad_sq_sums.as_mut().expect("DRO arena")[flat_index] +=
                        gradient.grad * gradient.grad;
                }
                arena.counts[flat_index] += 1;
            }
        }
    }

    fn best_split_for_feature(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        if factor_context.is_some() || options.extra_trees_seed.is_some() {
            return Self::best_split_for_feature_inner(
                feature_histogram,
                node_id,
                options,
                GainStrategy::Standard,
                factor_context,
            );
        }
        if options.requires_grad_sq() {
            return dro_scan::best_split_dro_numeric_simd(feature_histogram, node_id, options);
        }
        // Standard-path bin-scan goes through the SIMD-vectorized fast path.
        // The morph path retains the scalar implementation because its gain
        // formula calls `tanh`/`ln`/`exp`, which are not safely vectorizable
        // through the `wide` crate.
        Self::best_split_for_feature_standard_simd(feature_histogram, node_id, options)
    }

    /// SIMD-vectorized standard-gain bin-scan for a single numeric feature.
    ///
    /// This is the fast path used by `best_split_for_feature` when the gain
    /// strategy is `GainStrategy::Standard`. Cumulative left-side stats are
    /// computed scalar-sequentially (the prefix scan is inherently serial),
    /// then per-bin gain candidates are evaluated 8-wide with `f32x8`.
    ///
    /// Output is byte-identical to `best_split_for_feature_inner(_, _, _,
    /// GainStrategy::Standard)` within float-rounding tolerance (verified by
    /// the parity tests in this module).
    fn best_split_for_feature_standard_simd(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
    ) -> Option<SplitCandidate> {
        use crate::simd::{f32x8, l1_threshold_f32x8};
        use wide::{CmpGe, CmpGt};

        const EPSILON: f32 = 1e-6;

        if feature_histogram.len() < 2 {
            return None;
        }

        let grad_sums = feature_histogram.grad_sums();
        let hess_sums = feature_histogram.hess_sums();
        let counts = feature_histogram.counts();

        // Extract missing-value stats if the histogram covers the NaN bin.
        let missing_bin_idx = feature_histogram.missing_index(options.missing_bin_index);
        let (missing_grad, missing_hess, missing_count) =
            if missing_bin_idx < feature_histogram.len() {
                (
                    grad_sums[missing_bin_idx],
                    hess_sums[missing_bin_idx],
                    counts[missing_bin_idx],
                )
            } else {
                (0.0_f32, 0.0_f32, 0_u32)
            };

        let bin_len = feature_histogram.len();
        let scan_limit = bin_len.min(missing_bin_idx);
        if scan_limit == 0 {
            return None;
        }
        let edge_limit = feature_histogram.edge_scan_limit(scan_limit);

        with_compact_split_scan_scratch(
            scan_limit,
            |cum_left_grad, cum_left_hess, cum_left_count, candidate_bins| {
                // Pre-compute scalar cumulative left-side stats. The prefix scan is
                // inherently sequential, so we keep it in scalar code.
                //
                // Only thresholds whose cumulative left stats differ from the
                // previous threshold's are kept as candidates (compacted into the
                // front of the scratch arrays, with their bin in
                // `candidate_bins`). A threshold whose left stats are bitwise
                // equal to its predecessor's -- an empty bin -- has a bitwise
                // equal gain, and the argmax below only replaces the running
                // best on a material improvement, so it can never be chosen.
                // Dropping it leaves the selected split unchanged, while a deep
                // node with a few dozen rows now evaluates a few dozen
                // thresholds per feature instead of every bin. Low-cardinality
                // features benefit at every depth.
                //
                // Runs of eight exactly-zero bins are skipped without touching
                // the accumulators: adding +0.0 leaves any value other than
                // -0.0 bitwise unchanged. Bin 0 is always a candidate (it is
                // the "only missing rows go left" threshold).
                let mut g = 0.0_f32;
                let mut h = 0.0_f32;
                let mut c = 0_u32;
                let mut candidate_count = 0usize;
                let mut chunk_start = 0usize;
                while chunk_start < scan_limit {
                    let chunk_end = (chunk_start + 8).min(scan_limit);
                    if chunk_start != 0
                        && !is_negative_zero(g)
                        && !is_negative_zero(h)
                        && bins_are_exactly_zero(
                            &grad_sums[chunk_start..chunk_end],
                            &hess_sums[chunk_start..chunk_end],
                            &counts[chunk_start..chunk_end],
                        )
                    {
                        chunk_start = chunk_end;
                        continue;
                    }
                    for i in chunk_start..chunk_end {
                        let previous = (g.to_bits(), h.to_bits(), c);
                        g += grad_sums[i];
                        h += hess_sums[i];
                        c += counts[i];
                        if i == 0 || (g.to_bits(), h.to_bits(), c) != previous {
                            cum_left_grad[candidate_count] = g;
                            cum_left_hess[candidate_count] = h;
                            cum_left_count[candidate_count] = c;
                            candidate_bins[candidate_count] = i as u32;
                            candidate_count += 1;
                        }
                    }
                    chunk_start = chunk_end;
                }

                // Node totals: the same left-to-right sum over every bin, so the
                // prefix above is its first `scan_limit` terms.
                let mut total_grad = g;
                let mut total_hess = h;
                let mut total_count = c;
                for index in scan_limit..bin_len {
                    total_grad += grad_sums[index];
                    total_hess += hess_sums[index];
                    total_count += counts[index];
                }

                if total_hess <= options.min_child_hessian {
                    return None;
                }

                let nm_total_grad = total_grad - missing_grad;
                let nm_total_hess = total_hess - missing_hess;
                let nm_total_count = total_count.saturating_sub(missing_count);

                let parent_denom = total_hess + options.l2_lambda + EPSILON;
                let parent_grad = l1_threshold_gradient(total_grad, options.l1_alpha);
                let parent_gain_term = (parent_grad * parent_grad) / parent_denom;

                // Per-NaN-direction broadcast values.
                let l1_alpha = options.l1_alpha;
                let l2_lambda = options.l2_lambda;
                let min_child_hessian = options.min_child_hessian;
                let min_rows = options.min_rows_per_leaf as f32;
                let min_leaf_mag = options.min_leaf_magnitude;
                let nm_total_grad_v = f32x8::splat(nm_total_grad);
                let nm_total_hess_v = f32x8::splat(nm_total_hess);
                let nm_total_count_f = nm_total_count as f32;
                let nm_total_count_v = f32x8::splat(nm_total_count_f);
                let missing_grad_v = f32x8::splat(missing_grad);
                let missing_hess_v = f32x8::splat(missing_hess);
                let missing_count_f = missing_count as f32;
                let missing_count_v = f32x8::splat(missing_count_f);
                let l2_lambda_v = f32x8::splat(l2_lambda);
                let eps_v = f32x8::splat(EPSILON);
                let min_child_hess_v = f32x8::splat(min_child_hessian);
                let min_rows_v = f32x8::splat(min_rows);
                let min_leaf_mag_v = f32x8::splat(min_leaf_mag);
                let parent_gain_term_v = f32x8::splat(parent_gain_term);
                let neg_inf_v = f32x8::splat(f32::NEG_INFINITY);

                // Best result tracking — store as (gain, threshold_bin, default_left).
                // Final SplitCandidate is built once at the end from the cumulative arrays.
                let mut best_gain = 0.0_f32;
                let mut best_candidate: usize = usize::MAX;
                let mut best_default_left = false;

                // With no missing rows in the node (all three missing stats
                // exactly zero), routing them right produces bitwise the same
                // candidates as routing them left, so the second pass could
                // never materially beat the first and is skipped.
                let has_missing = missing_count != 0
                    || missing_grad.to_bits() != 0
                    || missing_hess.to_bits() != 0;
                let directions: &[bool] = if has_missing { &[true, false] } else { &[true] };

                // For each NaN direction, evaluate gain across the candidate
                // thresholds in 8-wide chunks.
                for &default_left in directions {
                    let nan_left_mask = default_left;
                    // For each chunk-of-8 starting at `chunk_start`:
                    let mut chunk_start = 0usize;
                    while chunk_start < candidate_count {
                        let chunk_end = (chunk_start + 8).min(candidate_count);
                        let chunk_len = chunk_end - chunk_start;

                        // Load 8 lanes of cumulative left stats (zero-pad the tail).
                        let mut lg_arr = [0.0_f32; 8];
                        let mut lh_arr = [0.0_f32; 8];
                        let mut lc_arr = [0.0_f32; 8];
                        for j in 0..chunk_len {
                            lg_arr[j] = cum_left_grad[chunk_start + j];
                            lh_arr[j] = cum_left_hess[chunk_start + j];
                            lc_arr[j] = cum_left_count[chunk_start + j] as f32;
                        }
                        let lg_v = f32x8::from(lg_arr);
                        let lh_v = f32x8::from(lh_arr);
                        let lc_v = f32x8::from(lc_arr);

                        // Right-side stats (before NaN routing).
                        let rg_v = nm_total_grad_v - lg_v;
                        let rh_v = nm_total_hess_v - lh_v;
                        let rc_v = nm_total_count_v - lc_v;

                        // Apply NaN-direction routing.
                        let (eff_lg, eff_lh, eff_lc, eff_rg, eff_rh, eff_rc) = if nan_left_mask {
                            (
                                lg_v + missing_grad_v,
                                lh_v + missing_hess_v,
                                lc_v + missing_count_v,
                                rg_v,
                                rh_v,
                                rc_v,
                            )
                        } else {
                            (
                                lg_v,
                                lh_v,
                                lc_v,
                                rg_v + missing_grad_v,
                                rh_v + missing_hess_v,
                                rc_v + missing_count_v,
                            )
                        };

                        // L1-thresholded gradient sums.
                        let lg_l1 = l1_threshold_f32x8(eff_lg, l1_alpha);
                        let rg_l1 = l1_threshold_f32x8(eff_rg, l1_alpha);

                        // Denominators.
                        let l_denom = eff_lh + l2_lambda_v + eps_v;
                        let r_denom = eff_rh + l2_lambda_v + eps_v;

                        // Gain.
                        let gain_v = (lg_l1 * lg_l1) / l_denom + (rg_l1 * rg_l1) / r_denom
                            - parent_gain_term_v;

                        // Validity mask:
                        //   eff_lc >= min_rows_per_leaf
                        //   eff_rc >= min_rows_per_leaf
                        //   eff_lh > min_child_hessian
                        //   eff_rh > min_child_hessian
                        let lc_ok = eff_lc.cmp_ge(min_rows_v);
                        let rc_ok = eff_rc.cmp_ge(min_rows_v);
                        let lh_ok = eff_lh.cmp_gt(min_child_hess_v);
                        let rh_ok = eff_rh.cmp_gt(min_child_hess_v);
                        // Combine via bitwise AND on the float-mask representation.
                        let valid_mask = lc_ok & rc_ok & lh_ok & rh_ok;

                        // min_leaf_magnitude filter: candidate is rejected when BOTH
                        // sides' leaf magnitudes are below the threshold.
                        let final_gain = if min_leaf_mag > 0.0 {
                            let l_leaf_mag = lg_l1.abs() / l_denom;
                            let r_leaf_mag = rg_l1.abs() / r_denom;
                            // pass if either side >= min_leaf_mag (i.e. NOT both below).
                            let l_passes = l_leaf_mag.cmp_ge(min_leaf_mag_v);
                            let r_passes = r_leaf_mag.cmp_ge(min_leaf_mag_v);
                            let leaf_mag_ok = l_passes | r_passes;
                            let combined = valid_mask & leaf_mag_ok;
                            // If combined-mask is all-ones (lane valid), keep gain;
                            // else replace with -inf.
                            combined.blend(gain_v, neg_inf_v)
                        } else {
                            valid_mask.blend(gain_v, neg_inf_v)
                        };

                        // Extract gain to scalar for tail-masking, edge-threshold
                        // rejection, and horizontal argmax. The lane-extract overhead
                        // is small (8 floats) compared to the vectorized gain math.
                        let mut g_arr = final_gain.to_array();
                        // Mask out tail-padded lanes.
                        for slot in g_arr.iter_mut().skip(chunk_len) {
                            *slot = f32::NEG_INFINITY;
                        }
                        // A lane can only win by materially exceeding the
                        // running best, which needs `gain > best_gain`. When no
                        // lane clears that, the edge filter (which only lowers
                        // gains) and the argmax below cannot change anything.
                        // `f32::max` skips NaN lanes, which never win either.
                        let chunk_max = g_arr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if chunk_max <= best_gain {
                            chunk_start = chunk_end;
                            continue;
                        }
                        // Skip "edge" thresholds where left covers all non-missing bins.
                        // Replicates the scalar check:
                        //   if threshold_bin + 1 >= edge_limit && nm_total_count == left_count { skip }
                        for (j, slot) in g_arr.iter_mut().take(chunk_len).enumerate() {
                            let threshold_bin = candidate_bins[chunk_start + j] as usize;
                            let left_count = cum_left_count[chunk_start + j];
                            if threshold_bin + 1 >= edge_limit && nm_total_count == left_count {
                                *slot = f32::NEG_INFINITY;
                            }
                        }
                        // Horizontal argmax for this chunk against the running best.
                        for (j, &g) in g_arr.iter().take(chunk_len).enumerate() {
                            if gain_materially_exceeds(g, best_gain) {
                                best_gain = g;
                                best_candidate = chunk_start + j;
                                best_default_left = default_left;
                            }
                        }

                        chunk_start = chunk_end;
                    }
                }

                if best_candidate == usize::MAX {
                    return None;
                }

                // Reconstruct the chosen candidate's stats from the cumulative arrays.
                let threshold_bin = candidate_bins[best_candidate] as usize;
                let left_grad = cum_left_grad[best_candidate];
                let left_hess = cum_left_hess[best_candidate];
                let left_count = cum_left_count[best_candidate];
                let right_grad = nm_total_grad - left_grad;
                let right_hess = nm_total_hess - left_hess;
                let right_count = nm_total_count.saturating_sub(left_count);

                let (eff_lg, eff_lh, eff_lq, eff_lc, eff_rg, eff_rh, eff_rq, eff_rc) =
                    if best_default_left {
                        (
                            left_grad + missing_grad,
                            left_hess + missing_hess,
                            0.0,
                            left_count + missing_count,
                            right_grad,
                            right_hess,
                            0.0,
                            right_count,
                        )
                    } else {
                        (
                            left_grad,
                            left_hess,
                            0.0,
                            left_count,
                            right_grad + missing_grad,
                            right_hess + missing_hess,
                            0.0,
                            right_count + missing_count,
                        )
                    };

                Some(SplitCandidate {
                    node_id,
                    feature_index: feature_histogram.feature_index(),
                    threshold_bin: threshold_bin as u16,
                    gain: best_gain,
                    default_left: best_default_left,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: eff_lg,
                        hess_sum: eff_lh,
                        grad_sq_sum: eff_lq,
                        row_count: eff_lc,
                    },
                    right_stats: NodeStats {
                        grad_sum: eff_rg,
                        hess_sum: eff_rh,
                        grad_sq_sum: eff_rq,
                        row_count: eff_rc,
                    },
                })
            },
        )
    }

    /// Shared scaffold for numeric split finding, parameterised by gain strategy.
    ///
    /// This is the single source of truth for:
    /// - Missing-bin extraction
    /// - Total-hessian guard
    /// - Forward-scan accumulation
    /// - NaN-direction candidate generation
    /// - L1 thresholding (applied to both left and right gradient sums)
    /// - EPSILON denominators (1e-6)
    /// - `min_leaf_magnitude` filtering
    /// - `SplitCandidate` construction
    ///
    /// The ONLY divergence point is the gain formula, controlled by `GainStrategy`.
    fn best_split_for_feature_inner(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        Self::best_split_for_feature_inner_with_floor(
            feature_histogram,
            node_id,
            options,
            strategy,
            factor_context,
            0.0,
        )
    }

    fn best_split_for_feature_inner_with_floor(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        if let Some(ctx) = factor_context {
            return with_factor_split_scratch(ctx.exposures.factor_count, |scratch| {
                Self::best_split_for_feature_inner_with_scratch(
                    feature_histogram,
                    node_id,
                    options,
                    strategy,
                    factor_context,
                    Some(scratch),
                    min_gain_floor,
                )
            });
        }
        Self::best_split_for_feature_inner_with_scratch(
            feature_histogram,
            node_id,
            options,
            strategy,
            factor_context,
            None,
            min_gain_floor,
        )
    }

    fn best_split_for_feature_inner_with_scratch(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
        mut factor_scratch: Option<&mut FactorSplitScratch>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        const EPSILON: f32 = 1e-6;

        if feature_histogram.len() < 2 {
            return None;
        }

        // Extract missing-value stats if the histogram covers the NaN bin.
        let missing_bin_idx = feature_histogram.missing_index(options.missing_bin_index);
        let (missing_grad, missing_hess, missing_grad_sq, missing_count) =
            if missing_bin_idx < feature_histogram.len() {
                let mb = feature_histogram.bin(missing_bin_idx).expect("bounded bin");
                (mb.grad_sum, mb.hess_sum, mb.grad_sq_sum, mb.count)
            } else {
                (0.0, 0.0, 0.0, 0)
            };

        let mut total_grad = 0.0_f32;
        let mut total_hess = 0.0_f32;
        let mut total_grad_sq = 0.0_f32;
        let mut total_count = 0_u32;
        for bin in feature_histogram.bins() {
            total_grad += bin.grad_sum;
            total_hess += bin.hess_sum;
            total_grad_sq += bin.grad_sq_sum;
            total_count += bin.count;
        }

        if total_hess <= options.min_child_hessian {
            return None;
        }

        // Non-missing totals for the scan loop.
        let nm_total_grad = total_grad - missing_grad;
        let nm_total_hess = total_hess - missing_hess;
        let nm_total_grad_sq = total_grad_sq - missing_grad_sq;
        let nm_total_count = total_count.saturating_sub(missing_count);

        let parent_gain_term =
            split_gain_term(total_grad, total_hess, total_grad_sq, total_count, &options);
        let parent_grad_for_morph = if matches!(&strategy, GainStrategy::Morph(_)) {
            leaf_effective_gradient(
                total_grad,
                total_grad_sq,
                total_count,
                options.l1_alpha,
                options.dro_config.as_ref(),
            )
        } else {
            0.0
        };

        if let (Some(ctx), Some(scratch)) = (factor_context, factor_scratch.as_deref_mut()) {
            // Rows carry the matrix-wide missing bin, whatever the layout.
            scratch.prepare_numeric_prefix(
                ctx,
                feature_histogram.feature_index() as usize,
                feature_histogram.len().min(missing_bin_idx),
                options.missing_bin_index,
            );
        }
        let mut best_candidate: Option<SplitCandidate> = None;
        let mut best_gain = 0.0_f32;
        let mut left_grad = 0.0_f32;
        let mut left_hess = 0.0_f32;
        let mut left_grad_sq = 0.0_f32;
        let mut left_count = 0_u32;

        // Scan only non-missing bins (0..min(num_bins-1, MISSING_BIN-1)).
        let scan_limit = feature_histogram.len().min(missing_bin_idx);
        let edge_limit = feature_histogram.edge_scan_limit(scan_limit);

        // When extra_trees is enabled, pick one deterministic random threshold
        // between the first and last populated non-missing bin for this
        // (seed, node_id, feature_index).
        let extra_trees_target_bin: Option<usize> = options.extra_trees_seed.and_then(|et_seed| {
            let mut first_non_empty: Option<usize> = None;
            let mut last_non_empty: Option<usize> = None;
            for (idx, bin) in feature_histogram.bins().enumerate().take(scan_limit) {
                if bin.count > 0 {
                    if first_non_empty.is_none() {
                        first_non_empty = Some(idx);
                    }
                    last_non_empty = Some(idx);
                }
            }
            let (first, last) = (first_non_empty?, last_non_empty?);
            if first >= last {
                return Some(first);
            }
            let span = (last - first) as u64;
            let mut z = et_seed
                ^ (node_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (feature_histogram.feature_index() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            Some(first + (z % span) as usize)
        });

        for (threshold_bin, bin) in feature_histogram.bins().enumerate().take(scan_limit) {
            left_grad += bin.grad_sum;
            left_hess += bin.hess_sum;
            left_grad_sq += bin.grad_sq_sum;
            left_count += bin.count;
            if let Some(scratch) = factor_scratch.as_deref_mut() {
                scratch.add_numeric_threshold_bin_to_left(threshold_bin);
            }

            if let Some(target_bin) = extra_trees_target_bin
                && threshold_bin != target_bin
            {
                continue;
            }

            // Skip if this isn't a valid split point (need at least the
            // next non-missing bin on the right).
            if threshold_bin + 1 >= edge_limit && nm_total_count == left_count {
                continue;
            }

            let right_grad = nm_total_grad - left_grad;
            let right_hess = nm_total_hess - left_hess;
            let right_grad_sq = nm_total_grad_sq - left_grad_sq;
            let right_count = nm_total_count.saturating_sub(left_count);

            let candidates = [
                MissingDirectionCandidate {
                    left: ScalarSideStats {
                        grad: left_grad + missing_grad,
                        hess: left_hess + missing_hess,
                        grad_sq: left_grad_sq + missing_grad_sq,
                        count: left_count + missing_count,
                    },
                    right: ScalarSideStats {
                        grad: right_grad,
                        hess: right_hess,
                        grad_sq: right_grad_sq,
                        count: right_count,
                    },
                    default_left: true,
                },
                MissingDirectionCandidate {
                    left: ScalarSideStats {
                        grad: left_grad,
                        hess: left_hess,
                        grad_sq: left_grad_sq,
                        count: left_count,
                    },
                    right: ScalarSideStats {
                        grad: right_grad + missing_grad,
                        hess: right_hess + missing_hess,
                        grad_sq: right_grad_sq + missing_grad_sq,
                        count: right_count + missing_count,
                    },
                    default_left: false,
                },
            ];

            for candidate in candidates {
                let left = candidate.left;
                let right = candidate.right;
                let min_rows = options.min_rows_per_leaf as u32;
                if left.count < min_rows
                    || right.count < min_rows
                    || left.hess <= options.min_child_hessian
                    || right.hess <= options.min_child_hessian
                {
                    continue;
                }

                // Apply L1 thresholding uniformly before gain computation.
                let left_grad_for_gain = leaf_effective_gradient(
                    left.grad,
                    left.grad_sq,
                    left.count,
                    options.l1_alpha,
                    options.dro_config.as_ref(),
                );
                let right_grad_for_gain = leaf_effective_gradient(
                    right.grad,
                    right.grad_sq,
                    right.count,
                    options.l1_alpha,
                    options.dro_config.as_ref(),
                );
                let left_denom = left.hess + options.l2_lambda + EPSILON;
                let right_denom = right.hess + options.l2_lambda + EPSILON;

                // Apply min_leaf_magnitude filter uniformly.
                if options.min_leaf_magnitude > 0.0 {
                    let left_leaf_magnitude = left_grad_for_gain.abs() / left_denom;
                    let right_leaf_magnitude = right_grad_for_gain.abs() / right_denom;
                    if left_leaf_magnitude < options.min_leaf_magnitude
                        && right_leaf_magnitude < options.min_leaf_magnitude
                    {
                        continue;
                    }
                }

                let mut gain = match &strategy {
                    GainStrategy::Standard => {
                        split_gain_term(left.grad, left.hess, left.grad_sq, left.count, &options)
                            + split_gain_term(
                                right.grad,
                                right.hess,
                                right.grad_sq,
                                right.count,
                                &options,
                            )
                            - parent_gain_term
                    }
                    GainStrategy::Morph(morph) => {
                        use crate::morph::{MorphGainInputs, SplitSideStats, compute_morph_gain};
                        let inputs = MorphGainInputs {
                            parent: SplitSideStats {
                                gain_gradient_sum: parent_grad_for_morph,
                                info_gradient_sum: parent_grad_for_morph,
                                hessian_sum: total_hess,
                                count: total_count,
                            },
                            left: SplitSideStats {
                                gain_gradient_sum: left_grad_for_gain,
                                info_gradient_sum: left_grad_for_gain,
                                hessian_sum: left.hess,
                                count: left.count,
                            },
                            right: SplitSideStats {
                                gain_gradient_sum: right_grad_for_gain,
                                info_gradient_sum: right_grad_for_gain,
                                hessian_sum: right.hess,
                                count: right.count,
                            },
                            iteration: morph.iteration,
                            total_iterations: morph.total_iterations.max(1),
                            grad_mean: morph.grad_mean,
                            grad_std: morph.grad_std,
                            lambda_l2: options.l2_lambda,
                        };
                        compute_morph_gain(inputs, &morph.config, &morph.precomputed)
                    }
                };

                // The factor penalty is never negative, so a candidate whose
                // gain before it does not beat the best (or the cross-feature
                // floor) cannot win after: skip computing the penalty.
                if factor_context.is_some() && gain <= best_gain.max(min_gain_floor) {
                    continue;
                }
                if let (Some(ctx), Some(scratch)) = (factor_context, factor_scratch.as_deref_mut())
                {
                    let left_leaf_value = -left_grad_for_gain / left_denom;
                    let right_leaf_value = -right_grad_for_gain / right_denom;
                    let benchmark = ctx.benchmark.map(|terms| {
                        // The parent's own Newton value over both children.
                        let parent_leaf_value = -(left_grad_for_gain + right_grad_for_gain)
                            / (left.hess + right.hess + options.l2_lambda + EPSILON);
                        (terms, parent_leaf_value)
                    });
                    gain -= scratch.numeric_prefix_penalty(
                        candidate.default_left,
                        left_leaf_value,
                        right_leaf_value,
                        ctx.factor_penalty,
                        ctx.row_indices.len(),
                        benchmark,
                    );
                }

                if !gain.is_finite() {
                    continue;
                }

                if gain_materially_exceeds(gain, best_gain) {
                    best_gain = gain;
                    best_candidate = Some(SplitCandidate {
                        node_id,
                        feature_index: feature_histogram.feature_index(),
                        threshold_bin: threshold_bin as u16,
                        gain,
                        default_left: candidate.default_left,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: NodeStats {
                            grad_sum: left.grad,
                            hess_sum: left.hess,
                            grad_sq_sum: left.grad_sq,
                            row_count: left.count,
                        },
                        right_stats: NodeStats {
                            grad_sum: right.grad,
                            hess_sum: right.hess,
                            grad_sq_sum: right.grad_sq,
                            row_count: right.count,
                        },
                    });
                }
            }
        }

        best_candidate
    }

    /// Find the best categorical split for a feature using the Fisher-sort algorithm.
    ///
    /// Algorithm:
    /// 1. Extract per-category stats from histogram bins (0..num_categories)
    /// 2. Sort categories by `grad_sum / (hess_sum + l2_lambda + eps)` ascending
    /// 3. Prefix scan over sorted order to find best binary partition
    /// 4. Build bitset from the best partition
    fn best_split_for_categorical_feature(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        num_categories: usize,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        Self::best_split_for_categorical_feature_inner(
            feature_histogram,
            node_id,
            options,
            num_categories,
            GainStrategy::Standard,
            factor_context,
        )
    }

    /// Morph-mode best split for a single categorical feature.
    ///
    /// Thin wrapper around `best_split_for_categorical_feature_inner` with
    /// `GainStrategy::Morph`.
    #[cfg(test)]
    pub(crate) fn best_split_morph_categorical_feature(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: &SplitSelectionOptions,
        num_categories: usize,
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        Self::best_split_for_categorical_feature_inner(
            feature_histogram,
            node_id,
            *options,
            num_categories,
            GainStrategy::Morph(morph),
            factor_context,
        )
    }

    /// Shared scaffold for categorical split finding, parameterised by gain strategy.
    ///
    /// This is the single source of truth for:
    /// - Missing-bin extraction
    /// - Total-hessian guard
    /// - Fisher-sort ordering (by raw leaf score for standard mode, or by
    ///   DRO effective gradient score when robust scalar leaves are active)
    /// - Prefix-scan candidate generation
    /// - NaN-direction candidate generation
    /// - L1 thresholding (applied to both left and right gradient sums)
    /// - EPSILON denominators (1e-6)
    /// - `min_leaf_magnitude` filtering
    /// - Bitset construction
    /// - `SplitCandidate` construction
    ///
    /// The ONLY divergence point is the gain formula, controlled by `GainStrategy`.
    fn best_split_for_categorical_feature_inner(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        num_categories: usize,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        Self::best_split_for_categorical_feature_inner_with_floor(
            feature_histogram,
            node_id,
            options,
            num_categories,
            strategy,
            factor_context,
            0.0,
        )
    }

    fn best_split_for_categorical_feature_inner_with_floor(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        num_categories: usize,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        if let Some(ctx) = factor_context {
            return with_factor_split_scratch(ctx.exposures.factor_count, |scratch| {
                Self::best_split_for_categorical_feature_inner_with_scratch(
                    feature_histogram,
                    node_id,
                    options,
                    num_categories,
                    strategy,
                    factor_context,
                    Some(scratch),
                    min_gain_floor,
                )
            });
        }
        Self::best_split_for_categorical_feature_inner_with_scratch(
            feature_histogram,
            node_id,
            options,
            num_categories,
            strategy,
            factor_context,
            None,
            min_gain_floor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn best_split_for_categorical_feature_inner_with_scratch(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: SplitSelectionOptions,
        num_categories: usize,
        strategy: GainStrategy<'_>,
        factor_context: Option<&FactorSplitContext<'_>>,
        mut factor_scratch: Option<&mut FactorSplitScratch>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        const EPSILON: f32 = 1e-6;

        if num_categories < 2 {
            return None;
        }

        // Extract missing-value stats.
        let missing_bin_idx = feature_histogram.missing_index(options.missing_bin_index);
        let (missing_grad, missing_hess, missing_grad_sq, missing_count) =
            if missing_bin_idx < feature_histogram.len() {
                let mb = feature_histogram.bin(missing_bin_idx).expect("bounded bin");
                (mb.grad_sum, mb.hess_sum, mb.grad_sq_sum, mb.count)
            } else {
                (0.0, 0.0, 0.0, 0)
            };

        // Collect populated categories (bins 0..num_categories).
        let mut categories: Vec<(u16, f32, f32, f32, u32)> = Vec::new(); // (bin_id, grad, hess, grad_sq, count)
        let mut nm_total_grad = 0.0_f32;
        let mut nm_total_hess = 0.0_f32;
        let mut nm_total_grad_sq = 0.0_f32;
        let mut nm_total_count = 0_u32;

        let min_cat_count = options.min_data_per_group.max(1);
        let scan_limit = num_categories
            .min(feature_histogram.len())
            .min(missing_bin_idx);
        for bin_id in 0..scan_limit {
            let bin = feature_histogram.bin(bin_id).expect("bounded bin");
            if bin.count as usize >= min_cat_count {
                categories.push((
                    bin_id as u16,
                    bin.grad_sum,
                    bin.hess_sum,
                    bin.grad_sq_sum,
                    bin.count,
                ));
            }
            nm_total_grad += bin.grad_sum;
            nm_total_hess += bin.hess_sum;
            nm_total_grad_sq += bin.grad_sq_sum;
            nm_total_count += bin.count;
        }

        let eligible_count = categories.iter().map(|category| category.4).sum::<u32>();
        let prefix_count = if eligible_count < nm_total_count {
            categories.len()
        } else {
            categories.len().saturating_sub(1)
        };
        if prefix_count == 0 {
            return None;
        }

        let total_grad = nm_total_grad + missing_grad;
        let total_hess = nm_total_hess + missing_hess;
        let total_grad_sq = nm_total_grad_sq + missing_grad_sq;

        if total_hess <= options.min_child_hessian {
            return None;
        }

        let cat_options = SplitSelectionOptions {
            l2_lambda: options.l2_lambda + options.cat_l2,
            ..options
        };

        let total_count = nm_total_count + missing_count;
        let parent_gain_term = split_gain_term(
            total_grad,
            total_hess,
            total_grad_sq,
            total_count,
            &cat_options,
        );
        let parent_grad_for_morph = if matches!(&strategy, GainStrategy::Morph(_)) {
            leaf_effective_gradient(
                total_grad,
                total_grad_sq,
                total_count,
                options.l1_alpha,
                options.dro_config.as_ref(),
            )
        } else {
            0.0
        };

        // Sort categories by the same gradient signal used for leaf values.
        // For standard mode this preserves the historical raw-gradient Fisher
        // ordering. For DRO mode, the robust effective gradient can reorder
        // categories when gradient dispersion changes the leaf signal.
        let dro_sort_config = options.dro_config.filter(|config| config.radius > 0.0);
        let sort_reg = cat_options.l2_lambda + options.cat_smooth + EPSILON;
        categories.sort_by(|a, b| {
            let grad_a = if dro_sort_config.is_some() {
                leaf_effective_gradient(a.1, a.3, a.4, options.l1_alpha, dro_sort_config.as_ref())
            } else {
                a.1
            };
            let grad_b = if dro_sort_config.is_some() {
                leaf_effective_gradient(b.1, b.3, b.4, options.l1_alpha, dro_sort_config.as_ref())
            } else {
                b.1
            };
            let score_a = grad_a / (a.2 + sort_reg);
            let score_b = grad_b / (b.2 + sort_reg);
            score_a
                .partial_cmp(&score_b)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Prefix scan over sorted categories to find best partition.
        let mut best_candidate: Option<SplitCandidate> = None;
        let mut best_gain = 0.0_f32;
        let mut left_grad = 0.0_f32;
        let mut left_hess = 0.0_f32;
        let mut left_grad_sq = 0.0_f32;
        let mut left_count = 0_u32;
        if let (Some(ctx), Some(scratch)) = (factor_context, factor_scratch.as_deref_mut()) {
            let sorted_category_bins: Vec<u16> =
                categories.iter().map(|category| category.0).collect();
            scratch.prepare_categorical_prefix(
                ctx,
                feature_histogram.feature_index() as usize,
                &sorted_category_bins,
                options.missing_bin_index,
            );
        }

        // Rare categories stay on the right, including when the prefix contains
        // every eligible category.
        for k in 0..prefix_count {
            let (_, g, h, q, c) = categories[k];
            left_grad += g;
            left_hess += h;
            left_grad_sq += q;
            left_count += c;
            if let Some(scratch) = factor_scratch.as_deref_mut() {
                scratch.add_categorical_prefix_bin_to_left(k);
                categorical_bitset_for_prefix_into(
                    num_categories,
                    &categories,
                    k,
                    &mut scratch.categorical_bitset,
                );
            }

            let right_grad = nm_total_grad - left_grad;
            let right_hess = nm_total_hess - left_hess;
            let right_grad_sq = nm_total_grad_sq - left_grad_sq;
            let right_count = nm_total_count.saturating_sub(left_count);

            let candidates = [
                MissingDirectionCandidate {
                    left: ScalarSideStats {
                        grad: left_grad + missing_grad,
                        hess: left_hess + missing_hess,
                        grad_sq: left_grad_sq + missing_grad_sq,
                        count: left_count + missing_count,
                    },
                    right: ScalarSideStats {
                        grad: right_grad,
                        hess: right_hess,
                        grad_sq: right_grad_sq,
                        count: right_count,
                    },
                    default_left: true,
                },
                MissingDirectionCandidate {
                    left: ScalarSideStats {
                        grad: left_grad,
                        hess: left_hess,
                        grad_sq: left_grad_sq,
                        count: left_count,
                    },
                    right: ScalarSideStats {
                        grad: right_grad + missing_grad,
                        hess: right_hess + missing_hess,
                        grad_sq: right_grad_sq + missing_grad_sq,
                        count: right_count + missing_count,
                    },
                    default_left: false,
                },
            ];

            for candidate in candidates {
                let left = candidate.left;
                let right = candidate.right;
                let min_rows = options.min_rows_per_leaf as u32;
                if left.count < min_rows
                    || right.count < min_rows
                    || left.hess <= options.min_child_hessian
                    || right.hess <= options.min_child_hessian
                {
                    continue;
                }

                // Apply L1 thresholding uniformly before gain computation.
                let left_grad_for_gain = leaf_effective_gradient(
                    left.grad,
                    left.grad_sq,
                    left.count,
                    options.l1_alpha,
                    options.dro_config.as_ref(),
                );
                let right_grad_for_gain = leaf_effective_gradient(
                    right.grad,
                    right.grad_sq,
                    right.count,
                    options.l1_alpha,
                    options.dro_config.as_ref(),
                );
                let left_denom = left.hess + cat_options.l2_lambda + EPSILON;
                let right_denom = right.hess + cat_options.l2_lambda + EPSILON;

                // Apply min_leaf_magnitude filter uniformly.
                if options.min_leaf_magnitude > 0.0 {
                    let left_leaf_magnitude = left_grad_for_gain.abs() / left_denom;
                    let right_leaf_magnitude = right_grad_for_gain.abs() / right_denom;
                    if left_leaf_magnitude < options.min_leaf_magnitude
                        && right_leaf_magnitude < options.min_leaf_magnitude
                    {
                        continue;
                    }
                }

                let mut gain = match &strategy {
                    GainStrategy::Standard => {
                        split_gain_term(
                            left.grad,
                            left.hess,
                            left.grad_sq,
                            left.count,
                            &cat_options,
                        ) + split_gain_term(
                            right.grad,
                            right.hess,
                            right.grad_sq,
                            right.count,
                            &cat_options,
                        ) - parent_gain_term
                    }
                    GainStrategy::Morph(morph) => {
                        use crate::morph::{MorphGainInputs, SplitSideStats, compute_morph_gain};
                        let inputs = MorphGainInputs {
                            parent: SplitSideStats {
                                gain_gradient_sum: parent_grad_for_morph,
                                info_gradient_sum: parent_grad_for_morph,
                                hessian_sum: total_hess,
                                count: total_count,
                            },
                            left: SplitSideStats {
                                gain_gradient_sum: left_grad_for_gain,
                                info_gradient_sum: left_grad_for_gain,
                                hessian_sum: left.hess,
                                count: left.count,
                            },
                            right: SplitSideStats {
                                gain_gradient_sum: right_grad_for_gain,
                                info_gradient_sum: right_grad_for_gain,
                                hessian_sum: right.hess,
                                count: right.count,
                            },
                            iteration: morph.iteration,
                            total_iterations: morph.total_iterations.max(1),
                            grad_mean: morph.grad_mean,
                            grad_std: morph.grad_std,
                            lambda_l2: cat_options.l2_lambda,
                        };
                        compute_morph_gain(inputs, &morph.config, &morph.precomputed)
                    }
                };

                // The factor penalty is never negative, so a candidate whose
                // gain before it does not beat the best (or the cross-feature
                // floor) cannot win after: skip computing the penalty.
                if factor_context.is_some() && gain <= best_gain.max(min_gain_floor) {
                    continue;
                }
                if let (Some(ctx), Some(scratch)) = (factor_context, factor_scratch.as_deref_mut())
                {
                    let left_leaf_value = -left_grad_for_gain / left_denom;
                    let right_leaf_value = -right_grad_for_gain / right_denom;
                    let benchmark = ctx.benchmark.map(|terms| {
                        // The parent's own Newton value over both children.
                        let parent_leaf_value = -(left_grad_for_gain + right_grad_for_gain)
                            / (left.hess + right.hess + cat_options.l2_lambda + EPSILON);
                        (terms, parent_leaf_value)
                    });
                    gain -= scratch.categorical_prefix_penalty(
                        candidate.default_left,
                        left_leaf_value,
                        right_leaf_value,
                        ctx.factor_penalty,
                        ctx.row_indices.len(),
                        benchmark,
                    );
                }

                if !gain.is_finite() {
                    continue;
                }

                if gain_materially_exceeds(gain, best_gain) {
                    let bitset = if let Some(scratch) = factor_scratch.as_deref() {
                        scratch.categorical_bitset.clone()
                    } else {
                        categorical_bitset_for_prefix(num_categories, &categories, k)
                    };
                    best_gain = gain;
                    best_candidate = Some(SplitCandidate {
                        node_id,
                        feature_index: feature_histogram.feature_index(),
                        threshold_bin: 0, // unused for categorical
                        gain,
                        default_left: candidate.default_left,
                        is_categorical: true,
                        categorical_bitset: Some(bitset),
                        left_stats: NodeStats {
                            grad_sum: left.grad,
                            hess_sum: left.hess,
                            grad_sq_sum: left.grad_sq,
                            row_count: left.count,
                        },
                        right_stats: NodeStats {
                            grad_sum: right.grad,
                            hess_sum: right.hess,
                            grad_sq_sum: right.grad_sq,
                            row_count: right.count,
                        },
                    });
                }
            }
        }

        // One-vs-rest single-category splits for low-cardinality categoricals
        // when `max_cat_to_onehot > 0 && num_categories <= max_cat_to_onehot`.
        if options.max_cat_to_onehot > 0
            && num_categories <= options.max_cat_to_onehot
            && factor_context.is_none()
        {
            let bitset_bytes = num_categories.div_ceil(8).max(1);
            for &(cat_bin, g, h, q, c) in &categories {
                let right_grad = nm_total_grad - g;
                let right_hess = nm_total_hess - h;
                let right_grad_sq = nm_total_grad_sq - q;
                let right_count = nm_total_count.saturating_sub(c);

                let candidates = [
                    MissingDirectionCandidate {
                        left: ScalarSideStats {
                            grad: g + missing_grad,
                            hess: h + missing_hess,
                            grad_sq: q + missing_grad_sq,
                            count: c + missing_count,
                        },
                        right: ScalarSideStats {
                            grad: right_grad,
                            hess: right_hess,
                            grad_sq: right_grad_sq,
                            count: right_count,
                        },
                        default_left: true,
                    },
                    MissingDirectionCandidate {
                        left: ScalarSideStats {
                            grad: g,
                            hess: h,
                            grad_sq: q,
                            count: c,
                        },
                        right: ScalarSideStats {
                            grad: right_grad + missing_grad,
                            hess: right_hess + missing_hess,
                            grad_sq: right_grad_sq + missing_grad_sq,
                            count: right_count + missing_count,
                        },
                        default_left: false,
                    },
                ];

                for candidate in candidates {
                    let left = candidate.left;
                    let right = candidate.right;
                    let min_rows = options.min_rows_per_leaf as u32;
                    if left.count < min_rows
                        || right.count < min_rows
                        || left.hess <= options.min_child_hessian
                        || right.hess <= options.min_child_hessian
                    {
                        continue;
                    }
                    let left_grad_for_gain = leaf_effective_gradient(
                        left.grad,
                        left.grad_sq,
                        left.count,
                        options.l1_alpha,
                        options.dro_config.as_ref(),
                    );
                    let right_grad_for_gain = leaf_effective_gradient(
                        right.grad,
                        right.grad_sq,
                        right.count,
                        options.l1_alpha,
                        options.dro_config.as_ref(),
                    );
                    let left_denom = left.hess + cat_options.l2_lambda + EPSILON;
                    let right_denom = right.hess + cat_options.l2_lambda + EPSILON;
                    if options.min_leaf_magnitude > 0.0 {
                        let left_mag = left_grad_for_gain.abs() / left_denom;
                        let right_mag = right_grad_for_gain.abs() / right_denom;
                        if left_mag < options.min_leaf_magnitude
                            && right_mag < options.min_leaf_magnitude
                        {
                            continue;
                        }
                    }
                    let gain = match &strategy {
                        GainStrategy::Standard => {
                            split_gain_term(
                                left.grad,
                                left.hess,
                                left.grad_sq,
                                left.count,
                                &cat_options,
                            ) + split_gain_term(
                                right.grad,
                                right.hess,
                                right.grad_sq,
                                right.count,
                                &cat_options,
                            ) - parent_gain_term
                        }
                        GainStrategy::Morph(morph) => {
                            use crate::morph::{
                                MorphGainInputs, SplitSideStats, compute_morph_gain,
                            };
                            let inputs = MorphGainInputs {
                                parent: SplitSideStats {
                                    gain_gradient_sum: parent_grad_for_morph,
                                    info_gradient_sum: parent_grad_for_morph,
                                    hessian_sum: total_hess,
                                    count: total_count,
                                },
                                left: SplitSideStats {
                                    gain_gradient_sum: left_grad_for_gain,
                                    info_gradient_sum: left_grad_for_gain,
                                    hessian_sum: left.hess,
                                    count: left.count,
                                },
                                right: SplitSideStats {
                                    gain_gradient_sum: right_grad_for_gain,
                                    info_gradient_sum: right_grad_for_gain,
                                    hessian_sum: right.hess,
                                    count: right.count,
                                },
                                iteration: morph.iteration,
                                total_iterations: morph.total_iterations.max(1),
                                grad_mean: morph.grad_mean,
                                grad_std: morph.grad_std,
                                lambda_l2: cat_options.l2_lambda,
                            };
                            compute_morph_gain(inputs, &morph.config, &morph.precomputed)
                        }
                    };
                    if !gain.is_finite() {
                        continue;
                    }
                    if gain_materially_exceeds(gain, best_gain) {
                        let mut bitset = vec![0u8; bitset_bytes];
                        let idx = cat_bin as usize;
                        bitset[idx / 8] |= 1u8 << (idx % 8);
                        best_gain = gain;
                        best_candidate = Some(SplitCandidate {
                            node_id,
                            feature_index: feature_histogram.feature_index(),
                            threshold_bin: 0,
                            gain,
                            default_left: candidate.default_left,
                            is_categorical: true,
                            categorical_bitset: Some(bitset),
                            left_stats: NodeStats {
                                grad_sum: left.grad,
                                hess_sum: left.hess,
                                grad_sq_sum: left.grad_sq,
                                row_count: left.count,
                            },
                            right_stats: NodeStats {
                                grad_sum: right.grad,
                                hess_sum: right.hess,
                                grad_sq_sum: right.grad_sq,
                                row_count: right.count,
                            },
                        });
                    }
                }
            }
        }

        best_candidate
    }

    pub(crate) fn select_best_with_factor_pruning(
        histograms: &HistogramBundle,
        feature_weights: &[f32],
        noise: Option<SplitNoise>,
        allowed_features: Option<&[bool]>,
        find_unpenalized: impl Fn(HistogramFeatureView<'_>) -> Option<SplitCandidate>,
        find_penalized: impl Fn(HistogramFeatureView<'_>, f32) -> Option<SplitCandidate>,
    ) -> Option<SplitCandidate> {
        let features: Vec<HistogramFeatureView<'_>> = histograms
            .features()
            .filter(|fh| {
                allowed_features.is_none_or(|mask| {
                    mask.get(fh.feature_index() as usize)
                        .copied()
                        .unwrap_or(false)
                })
            })
            .collect();
        if features.is_empty() {
            return None;
        }

        // Upper-bound metadata per feature in original 0..F order.
        struct FeatureBound {
            allowed: bool,
            scale: f32,
            upper_score: f32,
        }

        let mut bounds = Vec::with_capacity(features.len());
        let mut seed_pos: Option<usize> = None;
        let mut seed_rank = f32::NEG_INFINITY;

        for (pos, &fh) in features.iter().enumerate() {
            let fi = fh.feature_index() as usize;
            let weight = feature_weights.get(fi).copied().unwrap_or(1.0);
            if weight.is_nan() || weight <= 0.0 {
                bounds.push(FeatureBound {
                    allowed: false,
                    scale: 0.0,
                    upper_score: f32::NEG_INFINITY,
                });
                continue;
            }
            let noise_mult = noise.map_or(1.0_f32, |n| {
                n.gain_multiplier(histograms.node_id, fh.feature_index())
            });
            let scale = weight * noise_mult;
            let unpenalized = find_unpenalized(fh);
            let (has_unpenalized, upper_score, rank_score) = match unpenalized {
                Some(cand) => {
                    // Margin covers gain_materially_exceeds (1e-6) and any
                    // SIMD-vs-scalar rounding differences in the unpenalized scan.
                    let g_hi = if cand.gain.is_finite() {
                        cand.gain + 1e-5_f32 * cand.gain.abs().max(1.0)
                    } else {
                        f32::INFINITY
                    };
                    let upper = g_hi * scale;
                    let upper = if upper.is_nan() { f32::INFINITY } else { upper };
                    let rank = cand.gain * scale;
                    let rank = if rank.is_nan() { f32::INFINITY } else { rank };
                    (true, upper, rank)
                }
                // No unpenalized candidate means no penalized one either (the
                // bound scan shares the penalized scan's gating and gain, and
                // the penalty is never negative), but the feature is still
                // scanned rather than pruned on that reasoning alone.
                None => (false, f32::INFINITY, f32::NEG_INFINITY),
            };
            if has_unpenalized && (seed_pos.is_none() || rank_score > seed_rank) {
                seed_pos = Some(pos);
                seed_rank = rank_score;
            }
            bounds.push(FeatureBound {
                allowed: true,
                scale,
                upper_score,
            });
        }

        // With no unpenalized candidate anywhere, seed from the first allowed
        // feature: every feature then has an infinite bound and is scanned.
        let seed_pos = seed_pos.or_else(|| bounds.iter().position(|b| b.allowed))?;
        let seed_candidate = find_penalized(features[seed_pos], 0.0);
        let seed_score = seed_candidate.as_ref().map(|c| {
            let weighted = apply_feature_weight(c, feature_weights);
            match noise {
                Some(n) => weighted * n.gain_multiplier(histograms.node_id, c.feature_index),
                None => weighted,
            }
        });

        let raw_floor_for = |floor_score: f32, scale: f32| -> f32 {
            if floor_score > 0.0 && scale.is_finite() && scale > 0.0 {
                let raw = floor_score / scale;
                if raw.is_finite() {
                    (raw - 2e-6_f32 * raw.max(1.0)).max(0.0)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        };

        if let Some(noise) = noise {
            let mut best: Option<(f32, SplitCandidate)> = None;
            for (pos, &fh) in features.iter().enumerate() {
                let bound = &bounds[pos];
                if !bound.allowed {
                    continue;
                }
                let candidate = if pos == seed_pos {
                    seed_candidate.clone()
                } else {
                    let mut min_gain_floor = 0.0_f32;
                    if pos < seed_pos {
                        if let Some(sn) = seed_score
                            && sn > 0.0
                        {
                            // Strict `>` on noise comparison means an earlier
                            // feature wins an exact tie with seed_pos.
                            if bound.upper_score < sn {
                                continue;
                            }
                            min_gain_floor = raw_floor_for(sn, bound.scale);
                        }
                    } else if let Some((bn, _)) = best.as_ref()
                        && *bn > 0.0
                    {
                        if bound.upper_score <= *bn {
                            continue;
                        }
                        min_gain_floor = raw_floor_for(*bn, bound.scale);
                    }
                    find_penalized(fh, min_gain_floor)
                };
                if let Some(candidate) = candidate
                    && feature_weight_allows_split(&candidate, feature_weights)
                {
                    let noisy = apply_feature_weight(&candidate, feature_weights)
                        * noise.gain_multiplier(histograms.node_id, candidate.feature_index);
                    if best.as_ref().is_none_or(|(gain, _)| noisy > *gain) {
                        best = Some((noisy, candidate));
                    }
                }
            }
            return best.map(|(_, candidate)| candidate);
        }

        let mut best: Option<(f32, SplitCandidate)> = None;
        for (pos, &fh) in features.iter().enumerate() {
            let bound = &bounds[pos];
            if !bound.allowed {
                continue;
            }
            let candidate = if pos == seed_pos {
                seed_candidate.clone()
            } else {
                let mut min_gain_floor = 0.0_f32;
                if pos < seed_pos {
                    if let Some(sw) = seed_score
                        && sw > 0.0
                    {
                        // Leave 2x tie tolerance margin so an earlier feature
                        // cannot be pruned when it might tie seed or disrupt
                        // a tolerance chain before seed_pos.
                        let safe_sw = (sw - 2e-6_f32 * sw.max(1.0)).max(0.0);
                        if bound.upper_score < safe_sw {
                            continue;
                        }
                        min_gain_floor = raw_floor_for(safe_sw, bound.scale);
                    }
                } else if let Some((bw, _)) = best.as_ref()
                    && *bw > 0.0
                {
                    if !gain_materially_exceeds(bound.upper_score, *bw) {
                        continue;
                    }
                    min_gain_floor = raw_floor_for(*bw, bound.scale);
                }
                find_penalized(fh, min_gain_floor)
            };
            if let Some(candidate) = candidate
                && feature_weight_allows_split(&candidate, feature_weights)
            {
                let weighted = apply_feature_weight(&candidate, feature_weights);
                if best
                    .as_ref()
                    .is_none_or(|(best_w, _)| gain_materially_exceeds(weighted, *best_w))
                {
                    best = Some((weighted, candidate));
                }
            }
        }
        best.map(|(_, candidate)| candidate)
    }

    pub(crate) fn best_split_with_options_internal(
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
        noise: Option<SplitNoise>,
    ) -> Option<SplitCandidate> {
        Self::best_split_with_options_internal_masked(
            histograms,
            options,
            feature_weights,
            categorical_features,
            factor_context,
            noise,
            None,
        )
    }

    pub(crate) fn best_split_with_options_internal_masked(
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
        noise: Option<SplitNoise>,
        allowed_features: Option<&[bool]>,
    ) -> Option<SplitCandidate> {
        let find_best_for = |fh: HistogramFeatureView<'_>,
                             ctx: Option<&FactorSplitContext<'_>>,
                             floor: f32|
         -> Option<SplitCandidate> {
            let fi = fh.feature_index() as usize;
            if let Some(mask) = allowed_features
                && !mask.get(fi).copied().unwrap_or(false)
            {
                return None;
            }
            if let Some(cat_info) = categorical_features.iter().find(|c| c.feature_index == fi) {
                Self::best_split_for_categorical_feature_inner_with_floor(
                    fh,
                    histograms.node_id,
                    options,
                    cat_info.num_categories,
                    GainStrategy::Standard,
                    ctx,
                    floor,
                )
            } else if ctx.is_some() {
                Self::best_split_for_feature_inner_with_floor(
                    fh,
                    histograms.node_id,
                    options,
                    GainStrategy::Standard,
                    ctx,
                    floor,
                )
            } else {
                Self::best_split_for_feature(fh, histograms.node_id, options, None)
            }
        };

        if factor_context.is_some() {
            // The bound for each feature comes from the same scalar scan the
            // penalized search runs, minus the penalty, so a feature's bound is
            // never below its penalized gain (the penalty is never negative).
            let bound_for = |fh: HistogramFeatureView<'_>| -> Option<SplitCandidate> {
                let fi = fh.feature_index() as usize;
                if categorical_features.iter().any(|c| c.feature_index == fi) {
                    find_best_for(fh, None, 0.0)
                } else {
                    Self::best_split_for_feature_inner_with_floor(
                        fh,
                        histograms.node_id,
                        options,
                        GainStrategy::Standard,
                        None,
                        0.0,
                    )
                }
            };
            return Self::select_best_with_factor_pruning(
                histograms,
                feature_weights,
                noise,
                allowed_features,
                bound_for,
                |fh, floor| find_best_for(fh, factor_context, floor),
            );
        }

        let find_best = |fh: HistogramFeatureView<'_>| find_best_for(fh, None, 0.0);

        // Deliberately sequential across features.
        //
        // Split finding scans `features x bins` already-built histogram bins --
        // microseconds of work for a typical node -- and it runs *inside*
        // node-level parallelism, so a Rayon fork/join here nests inside
        // another one. Profiling a 500k x 40 fit showed the summed worker time
        // for this stage ballooning from 0.29s single-threaded to 1.61s on ten
        // threads: 5.5x more CPU burned for the same work, purely in fork/join
        // and work-stealing contention. Removing the nesting was faster on
        // every shape measured, including 320-feature fits where feature-level
        // parallelism looked most likely to pay.
        //
        // Parallelism for this phase comes from the level's node-level
        // `par_iter` and, for histogram construction, from feature tiles.
        if let Some(noise) = noise {
            // Same candidates, compared on their noisy weighted gains. The
            // strict `>` keeps the first feature on ties, like the reduce
            // below.
            let mut best: Option<(f32, SplitCandidate)> = None;
            for candidate in histograms
                .features()
                .filter_map(find_best)
                .filter(|candidate| feature_weight_allows_split(candidate, feature_weights))
            {
                let noisy = apply_feature_weight(&candidate, feature_weights)
                    * noise.gain_multiplier(histograms.node_id, candidate.feature_index);
                if best.as_ref().is_none_or(|(gain, _)| noisy > *gain) {
                    best = Some((noisy, candidate));
                }
            }
            return best.map(|(_, candidate)| candidate);
        }
        {
            histograms
                .features()
                .filter_map(find_best)
                .filter(|candidate| feature_weight_allows_split(candidate, feature_weights))
                .reduce(|a, b| {
                    if gain_materially_exceeds(
                        apply_feature_weight(&b, feature_weights),
                        apply_feature_weight(&a, feature_weights),
                    ) {
                        b
                    } else {
                        a
                    }
                })
        }
    }

    pub(crate) fn best_split_morph_categorical_feature_with_floor(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: &SplitSelectionOptions,
        num_categories: usize,
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        Self::best_split_for_categorical_feature_inner_with_floor(
            feature_histogram,
            node_id,
            *options,
            num_categories,
            GainStrategy::Morph(morph),
            factor_context,
            min_gain_floor,
        )
    }

    /// Morph-mode best split for a single numeric feature.
    ///
    /// Ordinary numeric Morph uses the exhaustive SIMD scanner. DRO and
    /// factor-penalized modes retain the scalar oracle because their candidate
    /// formulas require additional per-bin state.
    #[cfg(test)]
    pub(crate) fn best_split_morph_numeric_feature(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: &SplitSelectionOptions,
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> Option<SplitCandidate> {
        Self::best_split_morph_numeric_feature_with_floor(
            feature_histogram,
            node_id,
            options,
            morph,
            factor_context,
            0.0,
        )
    }

    pub(crate) fn best_split_morph_numeric_feature_with_floor(
        feature_histogram: HistogramFeatureView<'_>,
        node_id: u32,
        options: &SplitSelectionOptions,
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
        min_gain_floor: f32,
    ) -> Option<SplitCandidate> {
        if options.dro_config.is_none() && factor_context.is_none() {
            return morph_scan::best_split_morph_numeric_simd(
                feature_histogram,
                node_id,
                *options,
                morph,
            );
        }
        Self::best_split_for_feature_inner_with_floor(
            feature_histogram,
            node_id,
            *options,
            GainStrategy::Morph(morph),
            factor_context,
            min_gain_floor,
        )
    }

    fn apply_split_with_stats_parallel_with_lookup(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split: &SplitCandidate,
        lookup: SplitRowLookup,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        let direction = SplitDirection::new(binned_matrix, split, lookup);
        let (left_row_indices, right_row_indices, left_stats, right_stats) =
            // The copy becomes the right child's buffer, so this costs no
            // more memory than allocating the right child would.
            Self::parallel_partition_with_stats(gradients, node.row_indices.clone(), &direction);

        Ok((
            PartitionResult {
                left_row_indices,
                right_row_indices,
            },
            left_stats,
            right_stats,
        ))
    }

    fn stable_partition_owned_rows(
        mut rows: Vec<u32>,
        left_capacity: usize,
        mut goes_left: impl FnMut(u32) -> bool,
    ) -> (Vec<u32>, Vec<u32>) {
        // Branch-free: every row is written to both the left buffer and the
        // in-place right prefix, and only the matching side's length
        // advances. A split sends rows left or right close to at random, so
        // a branch per row mispredicts often; the extra store is cheaper.
        // The right write never passes the read position, so reading
        // `rows[read_index]` still sees the original row.
        let mut left_rows = vec![0_u32; rows.len()];
        let mut left_len = 0;
        let mut right_len = 0;

        for read_index in 0..rows.len() {
            let row = rows[read_index];
            let left = goes_left(row);
            left_rows[left_len] = row;
            rows[right_len] = row;
            left_len += usize::from(left);
            right_len += usize::from(!left);
        }
        rows.truncate(right_len);
        left_rows.truncate(left_len);
        // Give back the buffer's unused half rather than holding twice the
        // left child's rows while it waits to be split.
        if left_rows.capacity() > left_capacity.max(left_len) {
            left_rows.shrink_to(left_capacity.max(left_len));
        }

        (left_rows, rows)
    }

    fn apply_split_owned_with_stats_parallel(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: NodeSlice,
        split: &SplitCandidate,
        lookup: SplitRowLookup,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        let direction = SplitDirection::new(binned_matrix, split, lookup);
        let (left_row_indices, right_row_indices, left_stats, right_stats) =
            Self::parallel_partition_with_stats(gradients, node.row_indices, &direction);

        Ok((
            PartitionResult {
                left_row_indices,
                right_row_indices,
            },
            left_stats,
            right_stats,
        ))
    }

    /// Stable partition of a large node, done chunk by chunk in parallel,
    /// with the children's gradient statistics gathered in the same pass.
    ///
    /// Each [`PARTITION_STATS_CHUNK_ROWS`]-row chunk is partitioned in place
    /// (left rows first, both sides in row order) while it sums its left and
    /// right gradients; the left rows are then gathered into a new buffer and
    /// the right rows slid down within `rows`, which becomes the right child.
    /// The children therefore list exactly the rows a serial stable
    /// partition would, and the statistics fold in fixed chunk order, so both
    /// are bit-identical to the two-pass version this replaced (a parallel
    /// pass for the statistics, then a serial pass over every row to
    /// partition it) and identical at any thread count. Chunk width depends
    /// only on the row count: deriving it from `current_num_threads()` would
    /// make the sums fold in a different order at each `n_jobs`.
    fn parallel_partition_with_stats(
        gradients: &[GradientPair],
        mut rows: Vec<u32>,
        direction: &SplitDirection<'_>,
    ) -> (Vec<u32>, Vec<u32>, NodeStats, NodeStats) {
        let chunk_size = PARTITION_STATS_CHUNK_ROWS;
        let chunk_results: Vec<(usize, ChunkStats)> = rows
            .par_chunks_mut(chunk_size)
            .map(|chunk| {
                let mut stats = ChunkStats::default();
                let mut right = [0_u32; PARTITION_STATS_CHUNK_ROWS];
                let mut left_len = 0;
                for read_index in 0..chunk.len() {
                    // Branch-free, as in `stable_partition_owned_rows`: the
                    // row is written to both sides and only one length moves.
                    // The left write never passes the read position.
                    let row = chunk[read_index];
                    let left = direction.goes_left(row);
                    chunk[left_len] = row;
                    right[read_index - left_len] = row;
                    left_len += usize::from(left);
                    let gradient = gradients[row as usize];
                    if left {
                        stats.left.add(gradient);
                    } else {
                        stats.right.add(gradient);
                    }
                }
                let right_len = chunk.len() - left_len;
                chunk[left_len..].copy_from_slice(&right[..right_len]);
                (left_len, stats)
            })
            .collect();

        // Gather every chunk's left rows into the left child in parallel,
        // then slide each chunk's right rows down to the front of `rows`,
        // which becomes the right child. Each move goes to a lower (or the
        // same) position than any row not yet moved, so a forward pass of
        // `copy_within` never overwrites a row before it is read.
        let total_left: usize = chunk_results.iter().map(|(left_len, _)| left_len).sum();
        let mut left_rows = vec![0_u32; total_left];
        {
            let mut left_free = left_rows.as_mut_slice();
            let mut copies = Vec::with_capacity(chunk_results.len());
            for (chunk, (left_len, _)) in rows.chunks(chunk_size).zip(&chunk_results) {
                let (left_to, left_rest) = std::mem::take(&mut left_free).split_at_mut(*left_len);
                left_free = left_rest;
                copies.push((left_to, &chunk[..*left_len]));
            }
            copies
                .into_par_iter()
                .with_min_len(8)
                .for_each(|(to, from)| to.copy_from_slice(from));
        }
        let mut right_len = 0;
        for (chunk_index, (left_len, _)) in chunk_results.iter().enumerate() {
            let chunk_start = chunk_index * chunk_size;
            let chunk_end = (chunk_start + chunk_size).min(rows.len());
            let rights = chunk_start + left_len..chunk_end;
            let count = rights.len();
            rows.copy_within(rights, right_len);
            right_len += count;
        }
        rows.truncate(right_len);
        let right_rows = rows;

        let mut left = NodeStatsAccumulator::default();
        let mut right = NodeStatsAccumulator::default();
        for (_, chunk) in chunk_results {
            left.merge(chunk.left);
            right.merge(chunk.right);
        }
        let left_count = left.row_count;
        let right_count = right.row_count;
        (
            left_rows,
            right_rows,
            left.into_node_stats(left_count),
            right.into_node_stats(right_count),
        )
    }
}

#[inline]
fn is_negative_zero(value: f32) -> bool {
    value.to_bits() == (-0.0_f32).to_bits()
}

/// Whether every bin in the run is exactly empty: zero count and +0.0 sums.
#[inline]
fn bins_are_exactly_zero(grad_sums: &[f32], hess_sums: &[f32], counts: &[u32]) -> bool {
    let mut bits = 0_u32;
    for ((grad, hess), count) in grad_sums.iter().zip(hess_sums).zip(counts) {
        bits |= grad.to_bits() | hess.to_bits() | count;
    }
    bits == 0
}

#[cfg(test)]
mod tests;
