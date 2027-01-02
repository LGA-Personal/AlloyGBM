use crate::MAX_CONTINUOUS_QUANTIZED_BIN_U8;
use crate::errors::predictor_error_to_pyerr;
use crate::quantization::{
    quantize_dense_values_linear_inplace_wide, quantize_dense_values_linear_rank_inplace_wide,
    quantize_linear_value,
};
use alloygbm_core::checked_dense_element_count;
use alloygbm_engine::{ArtifactCompatibilityMode, TrainedModel};
use alloygbm_predictor::soft::{SoftForest, SoftObjective, refit_leaf_values};
use alloygbm_predictor::{LeafAssignments, Predictor, PredictorError};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

pub(crate) fn checked_dense_prediction_elements(
    values_len: usize,
    row_count: usize,
    feature_count: usize,
) -> Result<usize, String> {
    let expected =
        checked_dense_element_count(row_count, feature_count).map_err(|error| error.to_string())?;
    if values_len != expected {
        return Err(format!(
            "values length {values_len} does not match row_count * feature_count {expected}"
        ));
    }
    Ok(expected)
}

pub(crate) fn checked_dense_prediction_bytes(
    bytes_len: usize,
    row_count: usize,
    feature_count: usize,
) -> Result<usize, String> {
    let expected_elements =
        checked_dense_element_count(row_count, feature_count).map_err(|error| error.to_string())?;
    let expected_bytes = expected_elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            format!(
                "row_count * feature_count * 4 overflows usize ({row_count} * {feature_count} * 4)"
            )
        })?;
    if bytes_len != expected_bytes {
        return Err(format!(
            "values_bytes length {bytes_len} does not match row_count * feature_count * 4 ({expected_bytes})"
        ));
    }
    Ok(expected_elements)
}

fn validate_predictor_feature_count(predictor: &Predictor, feature_count: usize) -> PyResult<()> {
    let model_feature_count = predictor.feature_count();
    if feature_count != model_feature_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "feature_count {feature_count} does not match model feature_count {model_feature_count}"
        )));
    }
    Ok(())
}

// -- Piece A: NativePredictorHandle ------------------------------------------

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativePredictorHandle {
    predictor: Predictor,
    /// Soft-routing view of `predictor`, built on first use and dropped
    /// whenever the thresholds are rewritten.
    soft_cache: std::sync::OnceLock<std::sync::Arc<SoftForest>>,
}

#[pymethods]
impl NativePredictorHandle {
    #[new]
    #[pyo3(signature = (artifact_bytes, strict=true))]
    fn new(artifact_bytes: &[u8], strict: bool) -> PyResult<Self> {
        let predictor = load_predictor_from_artifact_impl(artifact_bytes, strict)
            .map_err(predictor_error_to_pyerr)?;
        Ok(Self {
            predictor,
            soft_cache: std::sync::OnceLock::new(),
        })
    }

    fn predict_batch(&self, py: Python<'_>, rows: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch(&rows)
                .map_err(predictor_error_to_pyerr)
        })
    }

    fn predict_dense(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            predictor_predict_batch_dense_with_predictor(
                &self.predictor,
                row_count,
                feature_count,
                &values,
            )
            .map_err(predictor_error_to_pyerr)
        })
    }

    /// Predict from a numpy array (zero-copy). Requires float thresholds converted.
    fn predict_numpy(&self, py: Python<'_>, array: PyReadonlyArray2<f32>) -> PyResult<Vec<f32>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        // Access the underlying contiguous slice (zero-copy)
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        py.detach(|| {
            self.predictor
                .predict_batch_dense(values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Predict from a numpy array and return a numpy array, avoiding Python list materialization.
    fn predict_numpy_array<'py>(
        &self,
        py: Python<'py>,
        array: PyReadonlyArray2<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        let predictions = py.detach(|| {
            self.predictor
                .predict_batch_dense(values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })?;
        Ok(PyArray1::from_vec(py, predictions))
    }

    /// Predict from raw f32 bytes — zero Python-to-Rust list overhead.
    /// Requires float thresholds to be converted first (convert_thresholds_to_float).
    fn predict_dense_float_bytes(
        &self,
        py: Python<'_>,
        values_bytes: &[u8],
        row_count: usize,
        feature_count: usize,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch_dense_bytes(values_bytes, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Quantize raw f32 bytes to bins using linear scaling, then predict.
    /// Single-pass: fuses bytes→f32 conversion with quantization (one allocation).
    fn predict_dense_quantized_linear_bytes(
        &self,
        py: Python<'_>,
        values_bytes: &[u8],
        row_count: usize,
        feature_count: usize,
        feature_mins: Vec<f32>,
        feature_maxs: Vec<f32>,
    ) -> PyResult<Vec<f32>> {
        validate_predictor_feature_count(&self.predictor, feature_count)?;
        let total = checked_dense_prediction_bytes(values_bytes.len(), row_count, feature_count)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if feature_mins.len() != feature_count || feature_maxs.len() != feature_count {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "feature_mins/feature_maxs length must match feature_count",
            ));
        }
        py.detach(|| {
            // Fused bytes→f32+quantize (single allocation, parallel), then predict.
            let mut quantized = vec![0.0_f32; total];
            let chunk_size = 4096.max(row_count / rayon::current_num_threads().max(1));
            quantized
                .par_chunks_mut(chunk_size * feature_count)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let row_start = chunk_idx * chunk_size;
                    let rows_in_chunk = out_chunk.len() / feature_count;
                    for local_row in 0..rows_in_chunk {
                        let row_index = row_start + local_row;
                        let byte_base = row_index * feature_count * 4;
                        let out_base = local_row * feature_count;
                        for fi in 0..feature_count {
                            let bi = byte_base + fi * 4;
                            let value = f32::from_ne_bytes([
                                values_bytes[bi],
                                values_bytes[bi + 1],
                                values_bytes[bi + 2],
                                values_bytes[bi + 3],
                            ]);
                            // v0.9.0 Limitation 4 fix: preserve NaN through the
                            // f32 cast so the predictor's `is_nan` check fires
                            // and routes through `default_left`.
                            out_chunk[out_base + fi] = if value.is_nan() {
                                f32::NAN
                            } else {
                                quantize_linear_value(value, feature_mins[fi], feature_maxs[fi])
                                    as f32
                            };
                        }
                    }
                });
            predictor_predict_batch_dense_with_predictor(
                &self.predictor,
                row_count,
                feature_count,
                &quantized,
            )
            .map_err(predictor_error_to_pyerr)
        })
    }

    /// Quantize raw float values to bins using linear scaling, then predict.
    /// Avoids the Python-side quantization loop (1.95B iterations for 2.5M×780).
    #[pyo3(signature = (values, row_count, feature_count, feature_mins, feature_maxs, max_data_bin=None))]
    fn predict_dense_quantized_linear(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
        feature_mins: Vec<f32>,
        feature_maxs: Vec<f32>,
        max_data_bin: Option<u16>,
    ) -> PyResult<Vec<f32>> {
        validate_predictor_feature_count(&self.predictor, feature_count)?;
        checked_dense_prediction_elements(values.len(), row_count, feature_count)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if feature_mins.len() != feature_count || feature_maxs.len() != feature_count {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "feature_mins/feature_maxs length must match feature_count",
            ));
        }
        let mdb = max_data_bin.unwrap_or(MAX_CONTINUOUS_QUANTIZED_BIN_U8);
        py.detach(|| {
            let quantized = quantize_dense_values_linear_inplace_wide(
                &values,
                row_count,
                feature_count,
                &feature_mins,
                &feature_maxs,
                mdb,
            );
            predictor_predict_batch_dense_with_predictor(
                &self.predictor,
                row_count,
                feature_count,
                &quantized,
            )
            .map_err(predictor_error_to_pyerr)
        })
    }

    /// Convert bin-index thresholds to float thresholds using per-feature min/max.
    /// After calling this, predict_dense works directly on raw floats — no quantization needed.
    /// `max_data_bin` is the maximum data bin index (e.g. 254 for 256 bins, 510 for 512 bins).
    fn convert_thresholds_to_float(
        &mut self,
        feature_mins: Vec<f32>,
        feature_maxs: Vec<f32>,
        max_data_bin: u16,
    ) -> PyResult<()> {
        self.soft_cache = std::sync::OnceLock::new();
        self.predictor
            .convert_bin_thresholds_to_float(&feature_mins, &feature_maxs, max_data_bin)
            .map_err(predictor_error_to_pyerr)
    }

    /// Convert bin-index thresholds to float thresholds using per-feature quantile cuts.
    fn convert_thresholds_to_float_quantile(
        &mut self,
        feature_cuts: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        self.soft_cache = std::sync::OnceLock::new();
        self.predictor
            .convert_bin_thresholds_to_float_quantile(&feature_cuts)
            .map_err(predictor_error_to_pyerr)
    }

    /// Convert bin-index thresholds to float thresholds for pre-binned integer data.
    fn convert_thresholds_to_float_prebinned(&mut self) -> PyResult<()> {
        self.soft_cache = std::sync::OnceLock::new();
        self.predictor
            .convert_bin_thresholds_to_float_prebinned()
            .map_err(predictor_error_to_pyerr)
    }

    /// Quantize raw float values using selective rank (linear + rank fallback), then predict.
    #[pyo3(signature = (values, row_count, feature_count, feature_mins, feature_maxs, rank_flags, feature_sorted_values, max_data_bin=None))]
    fn predict_dense_quantized_linear_rank(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
        feature_mins: Vec<f32>,
        feature_maxs: Vec<f32>,
        rank_flags: Vec<bool>,
        feature_sorted_values: Vec<Vec<f32>>,
        max_data_bin: Option<u16>,
    ) -> PyResult<Vec<f32>> {
        validate_predictor_feature_count(&self.predictor, feature_count)?;
        checked_dense_prediction_elements(values.len(), row_count, feature_count)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if feature_mins.len() != feature_count || feature_maxs.len() != feature_count {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "feature_mins/feature_maxs length must match feature_count",
            ));
        }
        if rank_flags.len() != feature_count || feature_sorted_values.len() != feature_count {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rank_flags/feature_sorted_values length must match feature_count",
            ));
        }
        let mdb = max_data_bin.unwrap_or(MAX_CONTINUOUS_QUANTIZED_BIN_U8);
        py.detach(|| {
            let quantized = quantize_dense_values_linear_rank_inplace_wide(
                &values,
                row_count,
                feature_count,
                &feature_mins,
                &feature_maxs,
                &rank_flags,
                &feature_sorted_values,
                mdb,
            );
            predictor_predict_batch_dense_with_predictor(
                &self.predictor,
                row_count,
                feature_count,
                &quantized,
            )
            .map_err(predictor_error_to_pyerr)
        })
    }

    // -- Leaf indices ---------------------------------------------------------

    /// Leaf index and per-tree contribution for each row, from a C-contiguous
    /// float32 matrix already in the predictor's threshold space. Returns two
    /// `(n_rows, n_trees)` arrays: uint32 leaf indices and float32 outputs.
    fn predict_leaf_numpy<'py>(
        &self,
        py: Python<'py>,
        array: PyReadonlyArray2<f32>,
    ) -> PyResult<LeafArrays<'py>> {
        let shape = array.shape();
        let (row_count, feature_count) = (shape[0], shape[1]);
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        let leaves = py.detach(|| {
            self.predictor
                .predict_leaf_dense(values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })?;
        leaf_arrays(py, leaves, row_count)
    }

    /// Same as `predict_leaf_numpy` for a flat row-major list of values.
    fn predict_leaf_dense<'py>(
        &self,
        py: Python<'py>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
    ) -> PyResult<LeafArrays<'py>> {
        let leaves = py.detach(|| {
            self.predictor
                .predict_leaf_dense(&values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })?;
        leaf_arrays(py, leaves, row_count)
    }

    // -- Tree structure -------------------------------------------------------

    /// Every tree's nodes as flat numpy arrays in a dict (see
    /// `alloygbm_predictor::TreeArrays`). Thresholds are in the predictor's
    /// current threshold space (`use_float_thresholds`).
    fn tree_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let arrays = self.predictor.tree_arrays();
        let out = PyDict::new(py);
        out.set_item("use_float_thresholds", arrays.use_float_thresholds)?;
        out.set_item("output_count", arrays.output_count)?;
        out.set_item("baselines", PyArray1::from_vec(py, arrays.baselines))?;
        out.set_item("tree_offsets", PyArray1::from_vec(py, arrays.tree_offsets))?;
        out.set_item("tree_output", PyArray1::from_vec(py, arrays.tree_output))?;
        out.set_item("tree_root", PyArray1::from_vec(py, arrays.tree_root))?;
        out.set_item(
            "feature_index",
            PyArray1::from_vec(py, arrays.feature_index),
        )?;
        out.set_item("threshold", PyArray1::from_vec(py, arrays.threshold))?;
        out.set_item("left_child", PyArray1::from_vec(py, arrays.left_child))?;
        out.set_item("right_child", PyArray1::from_vec(py, arrays.right_child))?;
        out.set_item("left_value", PyArray1::from_vec(py, arrays.left_value))?;
        out.set_item("right_value", PyArray1::from_vec(py, arrays.right_value))?;
        out.set_item("default_left", PyArray1::from_vec(py, arrays.default_left))?;
        out.set_item(
            "is_categorical",
            PyArray1::from_vec(py, arrays.is_categorical),
        )?;
        out.set_item(
            "has_linear_leaf",
            PyArray1::from_vec(py, arrays.has_linear_leaf),
        )?;
        out.set_item(
            "bitset_offsets",
            PyArray1::from_vec(py, arrays.bitset_offsets),
        )?;
        out.set_item("bitsets", PyArray1::from_vec(py, arrays.bitsets))?;
        Ok(out)
    }

    // -- Soft routing and joint leaf refit ------------------------------------

    /// Raw scores `(n_rows, output_count)` with soft routing: numeric split
    /// `x < t` goes left with probability `sigmoid((t - x) * inv_tau[node])`
    /// (hard where `inv_tau` is infinite). `leaf_values` are in the soft
    /// forest's leaf order; paths below `prune` probability are skipped.
    fn soft_predict_raw<'py>(
        &self,
        py: Python<'py>,
        matrix: PyReadonlyArray2<f32>,
        leaf_values: PyReadonlyArray1<f64>,
        inv_tau: PyReadonlyArray1<f32>,
        prune: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let forest = self.soft_forest()?;
        let (n_rows, n_features) = (matrix.shape()[0], matrix.shape()[1]);
        let rows = matrix
            .as_slice()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("matrix must be C-contiguous"))?;
        let values = leaf_values.as_slice()?;
        let inv_tau = inv_tau.as_slice()?;
        let k = forest.output_count();
        let raw = py
            .detach(|| forest.predict_raw(rows, n_rows, n_features, values, inv_tau, prune))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        PyArray1::from_vec(py, raw).reshape([n_rows, k])
    }

    /// Hard-routed leaf per row and (non-empty) tree, `(n_rows, n_trees)`,
    /// numbered like the soft forest's leaves.
    fn soft_leaf_indices<'py>(
        &self,
        py: Python<'py>,
        matrix: PyReadonlyArray2<f32>,
    ) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let forest = self.soft_forest()?;
        let (n_rows, n_features) = (matrix.shape()[0], matrix.shape()[1]);
        let rows = matrix
            .as_slice()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("matrix must be C-contiguous"))?;
        let n_trees = forest.n_trees();
        let leaves = py
            .detach(|| forest.hard_leaf_indices(rows, n_rows, n_features))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        PyArray1::from_vec(py, leaves).reshape([n_rows, n_trees])
    }

    /// Jointly refit every leaf value (soft routing as in `soft_predict_raw`):
    /// minimise `loss + 1/2 sum penalty * (v - prior)^2` with L-BFGS from
    /// `start` (default `prior`). `objective` is "squared", "logistic" or
    /// "softmax". Returns
    /// `(leaf_values, iterations, objective_value)`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (matrix, targets, weights, objective, inv_tau, prior, penalty, max_iter, prune, start=None))]
    fn soft_refit_leaves<'py>(
        &self,
        py: Python<'py>,
        matrix: PyReadonlyArray2<f32>,
        targets: PyReadonlyArray1<f64>,
        weights: PyReadonlyArray1<f64>,
        objective: &str,
        inv_tau: PyReadonlyArray1<f32>,
        prior: PyReadonlyArray1<f64>,
        penalty: PyReadonlyArray1<f64>,
        max_iter: usize,
        prune: f64,
        start: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, f64)> {
        let forest = self.soft_forest()?;
        let objective = SoftObjective::parse(objective).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("unknown objective {objective:?}"))
        })?;
        let (n_rows, n_features) = (matrix.shape()[0], matrix.shape()[1]);
        let rows = matrix
            .as_slice()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("matrix must be C-contiguous"))?;
        let (targets, weights) = (targets.as_slice()?, weights.as_slice()?);
        let (inv_tau, prior, penalty) =
            (inv_tau.as_slice()?, prior.as_slice()?, penalty.as_slice()?);
        let start = start.as_ref().map(|s| s.as_slice()).transpose()?;
        let result = py
            .detach(|| {
                refit_leaf_values(
                    &forest, rows, n_rows, n_features, targets, weights, objective, inv_tau, prior,
                    penalty, max_iter, prune, start,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((
            PyArray1::from_vec(py, result.leaf_values),
            result.iterations,
            result.objective,
        ))
    }

    // -- Multi-class prediction -----------------------------------------------

    fn is_multiclass(&self) -> bool {
        self.predictor.is_multiclass()
    }

    fn num_classes(&self) -> Option<usize> {
        self.predictor.num_classes()
    }

    /// Multi-class prediction returning flat Vec of length n_rows * K.
    fn predict_multiclass(&self, py: Python<'_>, rows: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch_multiclass(&rows)
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Multi-class prediction from dense flat array.
    fn predict_dense_multiclass(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch_dense_multiclass(&values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Multi-class prediction from a numpy array (zero-copy).
    fn predict_numpy_multiclass(
        &self,
        py: Python<'_>,
        array: PyReadonlyArray2<f32>,
    ) -> PyResult<Vec<f32>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        py.detach(|| {
            self.predictor
                .predict_batch_dense_multiclass(values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Multi-class prediction from a numpy array returning a 2D numpy array,
    /// avoiding Python list materialization.
    fn predict_multiclass_numpy_array<'py>(
        &self,
        py: Python<'py>,
        array: PyReadonlyArray2<f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        let num_classes = self.predictor.num_classes().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("model is not a multiclass predictor")
        })?;
        let predictions = py.detach(|| {
            self.predictor
                .predict_batch_dense_multiclass(values, row_count, feature_count)
                .map_err(predictor_error_to_pyerr)
        })?;
        PyArray1::from_vec(py, predictions).reshape([row_count, num_classes])
    }

    /// Raw per-feature split-gain sums from the loaded artifact.
    fn gain_feature_importances(&self) -> Vec<f64> {
        self.predictor.gain_feature_importances().to_vec()
    }

    /// Single-output prediction from a numpy array with optional `num_iteration` and `raw`.
    #[pyo3(signature = (array, num_iteration=None, raw=false))]
    fn predict_numpy_with_options(
        &self,
        py: Python<'_>,
        array: PyReadonlyArray2<f32>,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PyResult<Vec<f32>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        py.detach(|| {
            self.predictor
                .predict_batch_dense_with_options(
                    values,
                    row_count,
                    feature_count,
                    num_iteration,
                    raw,
                )
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Single-output prediction from a flat dense buffer with optional `num_iteration` and `raw`.
    #[pyo3(signature = (values, row_count, feature_count, num_iteration=None, raw=false))]
    fn predict_dense_with_options(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch_dense_with_options(
                    &values,
                    row_count,
                    feature_count,
                    num_iteration,
                    raw,
                )
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Multi-class prediction from a numpy array with optional `num_iteration` and `raw`.
    #[pyo3(signature = (array, num_iteration=None, raw=false))]
    fn predict_numpy_multiclass_with_options(
        &self,
        py: Python<'_>,
        array: PyReadonlyArray2<f32>,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PyResult<Vec<f32>> {
        let shape = array.shape();
        let row_count = shape[0];
        let feature_count = shape[1];
        let array_view = array.as_array();
        let values = array_view.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("numpy array must be C-contiguous")
        })?;
        py.detach(|| {
            self.predictor
                .predict_batch_dense_multiclass_with_options(
                    values,
                    row_count,
                    feature_count,
                    num_iteration,
                    raw,
                )
                .map_err(predictor_error_to_pyerr)
        })
    }

    /// Multi-class prediction from a flat dense buffer with optional `num_iteration` and `raw`.
    #[pyo3(signature = (values, row_count, feature_count, num_iteration=None, raw=false))]
    fn predict_dense_multiclass_with_options(
        &self,
        py: Python<'_>,
        values: Vec<f32>,
        row_count: usize,
        feature_count: usize,
        num_iteration: Option<usize>,
        raw: bool,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            self.predictor
                .predict_batch_dense_multiclass_with_options(
                    &values,
                    row_count,
                    feature_count,
                    num_iteration,
                    raw,
                )
                .map_err(predictor_error_to_pyerr)
        })
    }
}

// -- Piece B: predict/shap implementation functions --------------------------

impl NativePredictorHandle {
    fn soft_forest(&self) -> PyResult<std::sync::Arc<SoftForest>> {
        if let Some(forest) = self.soft_cache.get() {
            return Ok(forest.clone());
        }
        let forest = std::sync::Arc::new(
            SoftForest::from_tree_arrays(&self.predictor.tree_arrays())
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        );
        Ok(self.soft_cache.get_or_init(|| forest).clone())
    }
}

type LeafArrays<'py> = (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>);

fn leaf_arrays(
    py: Python<'_>,
    leaves: LeafAssignments,
    row_count: usize,
) -> PyResult<LeafArrays<'_>> {
    let shape = [row_count, leaves.tree_count];
    let indices = PyArray1::from_vec(py, leaves.leaf_indices).reshape(shape)?;
    let outputs = PyArray1::from_vec(py, leaves.leaf_outputs).reshape(shape)?;
    Ok((indices, outputs))
}

fn load_predictor_from_artifact_impl(
    artifact_bytes: &[u8],
    strict: bool,
) -> Result<Predictor, PredictorError> {
    if strict {
        TrainedModel::from_artifact_bytes_with_mode(
            artifact_bytes,
            ArtifactCompatibilityMode::Strict,
        )
        .map_err(|error| {
            PredictorError::ContractViolation(format!(
                "canonical predictor path requires strict dual-section artifact: {error}"
            ))
        })?;
    }
    Predictor::from_artifact_bytes(artifact_bytes)
}

pub(crate) fn predictor_predict_batch_impl(
    artifact_bytes: &[u8],
    rows: &[Vec<f32>],
) -> Result<Vec<f32>, PredictorError> {
    let predictor = load_predictor_from_artifact_impl(artifact_bytes, false)?;
    predictor.predict_batch(rows)
}

fn predictor_predict_batch_dense_with_predictor(
    predictor: &Predictor,
    row_count: usize,
    feature_count: usize,
    values: &[f32],
) -> Result<Vec<f32>, PredictorError> {
    predictor.predict_batch_dense(values, row_count, feature_count)
}

fn predictor_predict_batch_dense_impl(
    artifact_bytes: &[u8],
    row_count: usize,
    feature_count: usize,
    values: &[f32],
) -> Result<Vec<f32>, PredictorError> {
    let predictor = load_predictor_from_artifact_impl(artifact_bytes, false)?;
    predictor_predict_batch_dense_with_predictor(&predictor, row_count, feature_count, values)
}

pub(crate) fn predictor_predict_batch_canonical_impl(
    artifact_bytes: &[u8],
    rows: &[Vec<f32>],
) -> Result<Vec<f32>, PredictorError> {
    let predictor = load_predictor_from_artifact_impl(artifact_bytes, true)?;
    predictor.predict_batch(rows)
}

fn predictor_predict_batch_canonical_dense_impl(
    artifact_bytes: &[u8],
    row_count: usize,
    feature_count: usize,
    values: &[f32],
) -> Result<Vec<f32>, PredictorError> {
    let predictor = load_predictor_from_artifact_impl(artifact_bytes, true)?;
    predictor_predict_batch_dense_with_predictor(&predictor, row_count, feature_count, values)
}

#[pyfunction]
pub(crate) fn predictor_predict_batch(
    py: Python<'_>,
    artifact_bytes: &[u8],
    rows: Vec<Vec<f32>>,
) -> PyResult<Vec<f32>> {
    py.detach(|| predictor_predict_batch_impl(artifact_bytes, &rows))
        .map_err(predictor_error_to_pyerr)
}

#[pyfunction]
pub(crate) fn predictor_predict_batch_dense(
    py: Python<'_>,
    artifact_bytes: &[u8],
    values: Vec<f32>,
    row_count: usize,
    feature_count: usize,
) -> PyResult<Vec<f32>> {
    py.detach(|| {
        predictor_predict_batch_dense_impl(artifact_bytes, row_count, feature_count, &values)
    })
    .map_err(predictor_error_to_pyerr)
}

#[pyfunction]
pub(crate) fn predictor_predict_batch_canonical(
    py: Python<'_>,
    artifact_bytes: &[u8],
    rows: Vec<Vec<f32>>,
) -> PyResult<Vec<f32>> {
    py.detach(|| predictor_predict_batch_canonical_impl(artifact_bytes, &rows))
        .map_err(predictor_error_to_pyerr)
}

#[pyfunction]
pub(crate) fn predictor_predict_batch_canonical_dense(
    py: Python<'_>,
    artifact_bytes: &[u8],
    values: Vec<f32>,
    row_count: usize,
    feature_count: usize,
) -> PyResult<Vec<f32>> {
    py.detach(|| {
        predictor_predict_batch_canonical_dense_impl(
            artifact_bytes,
            row_count,
            feature_count,
            &values,
        )
    })
    .map_err(predictor_error_to_pyerr)
}

// ── Raw-artifact prediction (v1.1.0+) ───────────────────────────────────────

/// Bin-to-float threshold conversion recorded in an artifact's optional
/// `FeatureBinning` section. Returns `Ok(false)` when the artifact has no such
/// section (artifacts exported before 1.1.0), in which case inputs are taken
/// to be bin indices, as before.
fn apply_artifact_feature_binning(
    predictor: &mut Predictor,
    artifact_bytes: &[u8],
) -> Result<bool, PredictorError> {
    let parsed = alloygbm_core::deserialize_model_artifact_v1(artifact_bytes)
        .map_err(PredictorError::Core)?;
    let Some(binning) = alloygbm_core::decode_optional_feature_binning_section(&parsed.sections)
        .map_err(PredictorError::Core)?
    else {
        return Ok(false);
    };
    if !binning.categorical_features.is_empty() {
        return Err(PredictorError::InvalidInput(format!(
            "this model has categorical features {:?}, whose category mappings are kept by the \
             Python estimator and not in the artifact; predict with the estimator (load_model or \
             pickle) instead of predict_from_artifact",
            binning.categorical_features
        )));
    }
    match binning.strategy.as_str() {
        "quantile" => {
            let cuts = binning.cuts.as_deref().ok_or_else(|| {
                PredictorError::InvalidInput("quantile feature binning is missing its cuts".into())
            })?;
            predictor.convert_bin_thresholds_to_float_quantile(cuts)?;
        }
        "linear" => {
            let (Some(mins), Some(maxs), Some(max_data_bin)) = (
                binning.mins.as_deref(),
                binning.maxs.as_deref(),
                binning.max_data_bin,
            ) else {
                return Err(PredictorError::InvalidInput(
                    "linear feature binning is missing its bounds".into(),
                ));
            };
            let max_data_bin = u16::try_from(max_data_bin).map_err(|_| {
                PredictorError::InvalidInput(format!(
                    "linear feature binning max_data_bin {max_data_bin} exceeds u16"
                ))
            })?;
            predictor.convert_bin_thresholds_to_float(mins, maxs, max_data_bin)?;
        }
        "prebinned" => predictor.convert_bin_thresholds_to_float_prebinned()?,
        "unsupported" => {
            return Err(PredictorError::InvalidInput(format!(
                "this model's feature binning can't be reproduced from the artifact ({}); predict \
                 with the estimator (load_model or pickle) instead of predict_from_artifact",
                binning
                    .unsupported_reason
                    .as_deref()
                    .unwrap_or("unsupported binning")
            )));
        }
        other => {
            return Err(PredictorError::InvalidInput(format!(
                "unknown feature binning strategy {other:?}"
            )));
        }
    }
    Ok(true)
}

fn predictor_predict_raw_dense_impl(
    artifact_bytes: &[u8],
    row_count: usize,
    feature_count: usize,
    values: &[f32],
) -> Result<Vec<f32>, PredictorError> {
    let mut predictor = load_predictor_from_artifact_impl(artifact_bytes, false)?;
    apply_artifact_feature_binning(&mut predictor, artifact_bytes)?;
    if row_count == 0 && values.is_empty() {
        // Lets callers check an artifact's binning before converting input.
        return Ok(Vec::new());
    }
    predictor.predict_batch_dense(values, row_count, feature_count)
}

/// Predict from a raw artifact on raw (unbinned) feature values, using the
/// artifact's `FeatureBinning` section to place raw values in bins.
#[pyfunction]
pub(crate) fn predictor_predict_raw_dense(
    py: Python<'_>,
    artifact_bytes: &[u8],
    values: Vec<f32>,
    row_count: usize,
    feature_count: usize,
) -> PyResult<Vec<f32>> {
    py.detach(|| {
        predictor_predict_raw_dense_impl(artifact_bytes, row_count, feature_count, &values)
    })
    .map_err(predictor_error_to_pyerr)
}

/// The artifact's recorded binning strategy, or `None` when it has no
/// `FeatureBinning` section. Unreadable artifact bytes raise `RuntimeError`;
/// a `FeatureBinning` section that is present but can't be decoded raises
/// `ValueError`, so callers never mistake it for an older artifact.
#[pyfunction]
pub(crate) fn artifact_feature_binning_strategy(artifact_bytes: &[u8]) -> PyResult<Option<String>> {
    let parsed = alloygbm_core::deserialize_model_artifact_v1(artifact_bytes)
        .map_err(|error| predictor_error_to_pyerr(PredictorError::Core(error)))?;
    let binning = alloygbm_core::decode_optional_feature_binning_section(&parsed.sections)
        .map_err(|error| {
            predictor_error_to_pyerr(PredictorError::InvalidInput(format!(
                "the artifact's feature binning section can't be read ({error}); re-export \
                 the artifact from the fitted model with this version of AlloyGBM"
            )))
        })?;
    Ok(binning.map(|payload| payload.strategy))
}

/// Return `artifact_bytes` with a `FeatureBinning` section describing how raw
/// feature values map to the trees' bin indices.
#[pyfunction]
#[pyo3(signature = (artifact_bytes, strategy, *, max_data_bin=None, cuts=None, mins=None, maxs=None, categorical_features=Vec::new(), unsupported_reason=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn artifact_with_feature_binning<'py>(
    py: Python<'py>,
    artifact_bytes: &[u8],
    strategy: String,
    max_data_bin: Option<u32>,
    cuts: Option<Vec<Vec<f32>>>,
    mins: Option<Vec<f32>>,
    maxs: Option<Vec<f32>>,
    categorical_features: Vec<u32>,
    unsupported_reason: Option<String>,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let payload = alloygbm_core::FeatureBinningPayload {
        format_version: alloygbm_core::FEATURE_BINNING_FORMAT_V1,
        strategy,
        max_data_bin,
        cuts,
        mins,
        maxs,
        categorical_features,
        unsupported_reason,
    };
    let bytes = alloygbm_core::artifact_with_feature_binning_section(artifact_bytes, &payload)
        .map_err(|error| predictor_error_to_pyerr(PredictorError::Core(error)))?;
    Ok(pyo3::types::PyBytes::new(py, &bytes))
}
