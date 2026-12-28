"""Grow-then-refine: refit a fitted AlloyGBM ensemble jointly (experimental).

Boosting grows each tree greedily and then freezes it. This module keeps the
trees' structure and re-optimizes their continuous parts *jointly*:

* ``mode="soft"`` (default) replaces each numeric split by a sigmoid of
  temperature ``tau = temperature * scale(feature)`` and refits every leaf
  value of every tree at once by gradient descent (L-BFGS), shrunk toward the
  boosted values. Prediction uses the same soft routing, so the model becomes
  a smooth function of the inputs. With ``train_thresholds=True`` the split
  thresholds are tuned too (in our tuning runs this added cost, not accuracy).
* ``mode="leaves"`` refits every leaf value jointly with hard routing
  (a "totally corrective" step).
* ``mode="trees"`` refits one multiplier per tree (shrunk toward 1), the
  coarsest totally corrective variant.

The pull toward the boosted model is a ridge penalty
``lambda / 2 * sum_l c_l (v_l - v_boosted_l)^2`` with ``c_l`` the leaf's row
count, so ``lambda -> inf`` returns the boosted model exactly. The strength
(and temperature) is chosen on an internal holdout: a second base model is
grown on the other rows, each candidate is refit on those rows and scored on
the holdout, and the boosted model itself is always a candidate. A refit must
beat it by ``min_improvement`` (relative) or the wrapper keeps plain AlloyGBM.
The chosen settings are then applied to a base model grown on all rows.

Supported objectives: squared error, binary log-loss and multiclass softmax.
Categorical splits and missing values are routed hard (as in the booster);
linear leaves are not supported.

The soft passes and every leaf refit, soft or hard, run in the Rust engine
(``alloygbm_predictor::soft``; set ``RAYON_NUM_THREADS`` to limit threads).
A refit routes the training rows once, stores each row's leaf weights, and
runs L-BFGS preconditioned by the Hessian diagonal over them. The settings
search warm-starts each refit from its neighbour on the lambda and
temperature path (the leaf refit is convex, so this saves iterations without
changing the optimum). ``train_thresholds=True`` runs in numpy, and
``backend="numpy"`` forces the reference implementation.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np

__all__ = [
    "TreeStructure",
    "RefitGBMRegressor",
    "RefitGBMClassifier",
]

_TINY = 1e-12


# ── Tree structure ───────────────────────────────────────────────────────


class TreeStructure:
    """Numpy view of a fitted AlloyGBM ensemble's trees.

    Built from the native predictor's ``tree_arrays()``. Leaves are numbered
    globally across trees; ``leaf_value[l]`` is the tree's contribution for
    rows that reach leaf ``l`` and ``leaf_output[l]`` the output (class) it
    adds to.
    """

    def __init__(self, arrays: dict) -> None:
        if np.any(np.asarray(arrays["has_linear_leaf"]) != 0):
            raise NotImplementedError("refit does not support linear leaves")
        offsets = np.asarray(arrays["tree_offsets"], dtype=np.int64)
        sizes = np.diff(offsets)
        tree_output = np.asarray(arrays["tree_output"], dtype=np.int64)
        tree_root = np.asarray(arrays["tree_root"], dtype=np.int64)
        n_nodes = int(offsets[-1])
        tree_of_node = np.repeat(np.arange(len(sizes)), sizes)

        def _globalize(local: np.ndarray) -> np.ndarray:
            local = np.asarray(local, dtype=np.int64)
            valid = local < sizes[tree_of_node]
            return np.where(valid, offsets[tree_of_node] + local, -1)

        self.use_float = bool(arrays["use_float_thresholds"])
        self.output_count = int(arrays["output_count"])
        self.baselines = np.asarray(arrays["baselines"], dtype=np.float64)
        self.n_nodes = n_nodes
        self.feature = np.asarray(arrays["feature_index"], dtype=np.int64)
        self.threshold = np.asarray(arrays["threshold"], dtype=np.float64)
        self.default_left = np.asarray(arrays["default_left"], dtype=bool)
        self.is_categorical = np.asarray(arrays["is_categorical"], dtype=bool)
        self.bitset_offsets = np.asarray(arrays["bitset_offsets"], dtype=np.int64)
        self.bitsets = np.asarray(arrays["bitsets"], dtype=np.uint8)
        self.children = np.stack(
            [_globalize(arrays["left_child"]), _globalize(arrays["right_child"])], axis=1
        )
        node_values = np.stack(
            [np.asarray(arrays["left_value"], np.float64), np.asarray(arrays["right_value"], np.float64)],
            axis=1,
        )
        nonempty = sizes > 0
        self.roots = offsets[:-1][nonempty] + tree_root[nonempty]
        self.tree_output = tree_output[nonempty]
        self.n_trees = int(nonempty.sum())

        # Leaves: one per (node, side) whose child is not a node.
        leaf_mask = self.children < 0
        leaf_node, leaf_side = np.nonzero(leaf_mask)
        self.n_leaves = len(leaf_node)
        self.slot_to_leaf = np.full((n_nodes, 2), -1, dtype=np.int64)
        self.slot_to_leaf[leaf_node, leaf_side] = np.arange(self.n_leaves)
        self.leaf_node = leaf_node
        self.leaf_side = leaf_side
        self.leaf_value = node_values[leaf_node, leaf_side]
        self.leaf_output = tree_output[tree_of_node[leaf_node]] if n_nodes else np.zeros(0, np.int64)
        self.leaf_tree = tree_of_node[leaf_node] if n_nodes else np.zeros(0, np.int64)

        # Parent links, then path incidence: M_left[node, leaf] = 1 when the
        # leaf's path goes left at node (right likewise).
        parent = np.full(n_nodes, -1, dtype=np.int64)
        parent_side = np.zeros(n_nodes, dtype=np.int64)
        for side in (0, 1):
            child = self.children[:, side]
            has = child >= 0
            parent[child[has]] = np.nonzero(has)[0]
            parent_side[child[has]] = side
        self._parent = parent
        self._parent_side = parent_side
        # Depth in splits, by walking every node up at once (vectorised).
        depth = np.zeros(n_nodes, dtype=np.int64)
        up = parent.copy()
        while n_nodes and (up >= 0).any():
            depth += up >= 0
            up = np.where(up >= 0, parent[np.maximum(up, 0)], -1)
        self.max_depth = int(depth[leaf_node].max()) + 1 if self.n_leaves else 0
        self._incidence = None

    def _path_incidence(self):
        """``(M_left, M_right)``: ``M_left[node, leaf] = 1`` when the leaf's
        path goes left at node (right likewise). Built on first use, since
        only the numpy threshold and tree-scale paths need it."""
        if self._incidence is None:
            from scipy import sparse

            n_nodes = len(self._parent)
            rows_l, cols_l, rows_r, cols_r = [], [], [], []
            for leaf in range(self.n_leaves):
                node, side = int(self.leaf_node[leaf]), int(self.leaf_side[leaf])
                while node >= 0:
                    (rows_l if side == 0 else rows_r).append(node)
                    (cols_l if side == 0 else cols_r).append(leaf)
                    side = int(self._parent_side[node])
                    node = int(self._parent[node])
            shape = (n_nodes, self.n_leaves)
            self._incidence = tuple(
                sparse.csr_array(
                    (np.ones(len(r)), (np.asarray(r, np.int64), np.asarray(c, np.int64))), shape=shape
                )
                for r, c in ((rows_l, cols_l), (rows_r, cols_r))
            )
        return self._incidence

    @property
    def m_left(self):
        return self._path_incidence()[0]

    @property
    def m_right(self):
        return self._path_incidence()[1]

    #: Native predictor handle with ``soft_predict_raw`` / ``soft_refit_leaves``
    #: (set by :meth:`from_model`); ``None`` means numpy only.
    native: Any = None

    @classmethod
    def from_model(cls, model: Any) -> "TreeStructure":
        structure = cls(model._tree_arrays())
        handle = model._ensure_native_predictor_handle()
        if callable(getattr(handle, "soft_refit_leaves", None)):
            structure.native = handle
        return structure

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("native", None)  # native handles do not pickle; reattach from the model
        state["_incidence"] = None  # rebuilt on demand
        return state

    def use_native(self, backend: str, matrix: np.ndarray | None = None) -> bool:
        """Whether to run on the Rust engine (``backend`` "auto", "native" or "numpy")."""
        if backend not in ("auto", "native", "numpy"):
            raise ValueError(f"backend must be 'auto', 'native' or 'numpy', got {backend!r}")
        ok = self.native is not None and (matrix is None or matrix.dtype == np.float32)
        if backend == "native" and not ok:
            raise RuntimeError("the native soft-refit engine is not available for this model")
        return backend != "numpy" and ok

    def hard_inv_tau(self) -> np.ndarray:
        return np.full(self.n_nodes, np.inf, dtype=np.float32)

    # -- hard routing -----------------------------------------------------

    def _categorical_left(self, x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        cat = np.where(np.isfinite(x), x, 0).astype(np.int64)
        start = self.bitset_offsets[nodes]
        length = self.bitset_offsets[nodes + 1] - start
        byte = cat // 8
        ok = (cat >= 0) & (byte < length)
        values = self.bitsets[np.where(ok, start + byte, 0)] if len(self.bitsets) else np.zeros_like(byte)
        bit = (values.astype(np.int64) >> (cat % 8)) & 1
        return np.where(ok, bit == 1, self.default_left[nodes])

    def went_left(self, x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """Hard routing decision for values ``x`` at (global) ``nodes``."""
        thr = self.threshold[nodes]
        left = x < thr if self.use_float else x <= thr
        cat = self.is_categorical[nodes]
        if np.any(cat):
            left = np.where(cat, self._categorical_left(x, nodes), left)
        return np.where(np.isnan(x), self.default_left[nodes], left)

    def leaf_indices(self, matrix: np.ndarray) -> np.ndarray:
        """Global leaf index per row and (non-empty) tree, ``(n, n_trees)``."""
        native = getattr(self.native, "soft_leaf_indices", None)
        if callable(native) and matrix.dtype == np.float32:
            return np.asarray(native(np.ascontiguousarray(matrix)), dtype=np.int64)
        n = matrix.shape[0]
        current = np.broadcast_to(self.roots, (n, self.n_trees)).copy()
        leaves = np.full((n, self.n_trees), -1, dtype=np.int64)
        for _ in range(self.max_depth + 1):
            active = leaves < 0
            if not active.any():
                break
            x = np.take_along_axis(matrix, self.feature[current], axis=1).astype(np.float64)
            side = (~self.went_left(x, current)).astype(np.int64)
            slot_leaf = self.slot_to_leaf[current, side]
            done = active & (slot_leaf >= 0)
            leaves[done] = slot_leaf[done]
            current = np.where(active & (slot_leaf < 0), self.children[current, side], current)
        return leaves

    def leaf_matrix(self, matrix: np.ndarray):
        """Sparse ``(n, n_leaves)`` 0/1 matrix of the leaf each row reaches."""
        from scipy import sparse

        leaves = self.leaf_indices(matrix)
        n = matrix.shape[0]
        # One entry per (row, tree), so the CSR arrays can be built directly.
        indptr = np.arange(n + 1, dtype=np.int64) * self.n_trees
        z = sparse.csr_array(
            (np.ones(leaves.size), leaves.ravel(), indptr), shape=(n, self.n_leaves)
        )
        z.sort_indices()
        return z

    def value_matrix(self, values: np.ndarray) -> np.ndarray:
        """Leaf values laid out ``(n_leaves, output_count)`` for ``Z @ V``."""
        out = np.zeros((self.n_leaves, self.output_count))
        out[np.arange(self.n_leaves), self.leaf_output] = values
        return out

    def raw_predict(
        self, matrix: np.ndarray, values: np.ndarray | None = None, hard_native: bool = True
    ) -> np.ndarray:
        """Raw scores ``(n, output_count)`` with hard routing.

        Uses the engine's hard walk when available (``hard_native``) and the
        sparse leaf matrix otherwise.
        """
        values = self.leaf_value if values is None else values
        if hard_native and self.use_native("auto", matrix):
            return np.asarray(
                self.native.soft_predict_raw(
                    np.ascontiguousarray(matrix), np.asarray(values, np.float64), self.hard_inv_tau(), 0.0
                )
            )
        z = self.leaf_matrix(matrix)
        return self.baselines[None, :] + z @ self.value_matrix(values)

    def leaf_tree_dense(self) -> np.ndarray:
        """Leaf -> index among non-empty trees."""
        tree_ids = np.unique(self.leaf_tree)
        return np.searchsorted(tree_ids, self.leaf_tree)


# ── Losses ───────────────────────────────────────────────────────────────


def _loss_and_grad(objective: str, raw: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Sum of weighted loss and its gradient w.r.t. raw scores ``(n, K)``."""
    if objective == "squared":
        r = raw[:, 0] - y
        return 0.5 * float(np.sum(w * r * r)), (w * r)[:, None]
    if objective == "logistic":
        f = raw[:, 0]
        loss = np.logaddexp(0.0, f) - y * f
        p = 0.5 * (1.0 + np.tanh(0.5 * f))
        return float(np.sum(w * loss)), (w * (p - y))[:, None]
    if objective == "softmax":
        m = raw.max(axis=1, keepdims=True)
        e = np.exp(raw - m)
        s = e.sum(axis=1, keepdims=True)
        logp = raw - m - np.log(s)
        idx = y.astype(np.int64)
        loss = -logp[np.arange(len(idx)), idx]
        grad = e / s
        grad[np.arange(len(idx)), idx] -= 1.0
        return float(np.sum(w * loss)), w[:, None] * grad
    raise ValueError(f"unknown objective {objective!r}")


def _mean_loss(objective: str, raw: np.ndarray, y: np.ndarray) -> float:
    loss, _ = _loss_and_grad(objective, raw, y, np.ones(len(y)))
    return loss / max(len(y), 1)


# ── Stage (a): joint leaf refit ──────────────────────────────────────────


def leaf_penalty_weights(z, w: np.ndarray, penalty: str) -> np.ndarray:
    """Per-leaf penalty weights ``c_l`` (see :func:`refit_leaf_values`)."""
    if penalty == "uniform":
        return np.ones(z.shape[1])
    if penalty == "leaf_size":
        return np.maximum(np.asarray(z.T @ w, dtype=np.float64), 1.0)
    raise ValueError(f"unknown penalty {penalty!r}")


def refit_leaf_values(
    structure: TreeStructure,
    z,
    y: np.ndarray,
    objective: str,
    lam: float,
    *,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 300,
    init: np.ndarray | None = None,
    penalty: str = "leaf_size",
    matrix: np.ndarray | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """Jointly refit all leaf values: ``min loss + lam/2 sum_l c_l (v_l - v0_l)^2``.

    ``z`` is the sparse leaf matrix of the training rows. With
    ``penalty="leaf_size"`` the per-leaf weight ``c_l`` is the (weighted) row
    count of the leaf, so ``lam`` is relative to each leaf's own data
    (``lam = 1``: the prior counts as much as the leaf's rows); with
    ``penalty="uniform"``, ``c_l = 1`` and ``lam`` is in rows. Returns new leaf
    values (same layout as ``structure.leaf_value``).

    When ``matrix`` (the rows in predictor space) is given and the model has
    the native engine, the refit runs in Rust (L-BFGS from the boosted values);
    otherwise in numpy/scipy (conjugate gradients for squared error).
    ``init`` is a warm start; the problem is convex, so it only changes how
    many iterations the solver needs.
    """
    v0 = structure.leaf_value
    if not math.isfinite(lam):
        return v0.copy()
    w = np.ones(z.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
    base = np.broadcast_to(structure.baselines, (z.shape[0], structure.output_count))
    out = structure.leaf_output
    pen = lam * leaf_penalty_weights(z, w, penalty)
    # The engine (preconditioned L-BFGS on the stored routing) handles every
    # objective; without it, squared error uses conjugate gradients on the
    # sparse leaf matrix and the others scipy's L-BFGS-B.
    if matrix is not None and structure.use_native(backend, matrix):
        values, _, _ = structure.native.soft_refit_leaves(
            np.ascontiguousarray(matrix), np.asarray(y, np.float64), w, objective,
            structure.hard_inv_tau(), np.asarray(v0, np.float64), np.asarray(pen, np.float64),
            int(max_iter), 0.0, None if init is None else np.asarray(init, np.float64),
        )
        return np.asarray(values)
    if objective == "squared":
        from scipy.sparse.linalg import LinearOperator, cg

        r = y - (base[:, 0] + z @ v0)
        n_leaves = structure.n_leaves
        op = LinearOperator(
            (n_leaves, n_leaves), matvec=lambda u: z.T @ (w * (z @ u)) + pen * u, dtype=np.float64
        )
        x0 = None if init is None else init - v0
        u, _ = cg(op, z.T @ (w * r), x0=x0, rtol=1e-8, maxiter=max_iter * 3)
        return v0 + u

    from scipy.optimize import minimize

    def fun(u: np.ndarray):
        raw = base + z @ structure.value_matrix(v0 + u)
        loss, g = _loss_and_grad(objective, raw, y, w)
        grad_leaf = (z.T @ g)[np.arange(structure.n_leaves), out]
        return loss + 0.5 * float(u @ (pen * u)), grad_leaf + pen * u

    x0 = np.zeros_like(v0) if init is None else init - v0
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return v0 + res.x


def refit_tree_scales(
    structure: TreeStructure,
    z,
    y: np.ndarray,
    objective: str,
    lam: float,
    *,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 300,
) -> np.ndarray:
    """One multiplier per tree, ``min loss + lam/2 ||a - 1||^2``; returns leaf values."""
    v0 = structure.leaf_value
    if not math.isfinite(lam):
        return v0.copy()
    from scipy import sparse
    from scipy.optimize import minimize

    w = np.ones(z.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
    leaf_tree = structure.leaf_tree_dense()
    n_trees = int(leaf_tree.max()) + 1 if len(leaf_tree) else 0
    assign = sparse.csr_array((v0, (np.arange(structure.n_leaves), leaf_tree)), shape=(structure.n_leaves, n_trees))
    d = z @ assign  # (n, n_trees) per-tree outputs
    d = d.toarray() if hasattr(d, "toarray") else np.asarray(d)
    tree_out = np.zeros(n_trees, dtype=np.int64)
    tree_out[leaf_tree] = structure.leaf_output
    k = structure.output_count
    base = np.broadcast_to(structure.baselines, (z.shape[0], k))
    onehot = np.zeros((n_trees, k))
    onehot[np.arange(n_trees), tree_out] = 1.0

    def fun(a: np.ndarray):
        raw = base + d @ (a[:, None] * onehot)
        loss, g = _loss_and_grad(objective, raw, y, w)
        grad = np.sum(d * g[:, tree_out], axis=0)
        delta = a - 1.0
        return loss + 0.5 * lam * float(delta @ delta), grad + lam * delta

    res = minimize(fun, np.ones(n_trees), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return v0 * res.x[leaf_tree]


# ── Stage (b): softened splits ───────────────────────────────────────────


class SoftEnsemble:
    """Soft-routed version of a :class:`TreeStructure`.

    Numeric split ``x < t`` becomes ``P(left) = sigmoid((t - x) / tau)`` with
    ``tau = temperature * scale[feature]``. Missing values and categorical
    splits stay hard. A leaf's weight is the product of its path's branch
    probabilities; the tree's output is the leaf values weighted that way.

    Forward and backward passes run level by level over the nodes (reach
    probabilities top-down, expected subtree values bottom-up), in row
    batches spread over threads.
    """

    def __init__(
        self,
        structure: TreeStructure,
        feature_scale: np.ndarray,
        temperature: float,
        *,
        batch_rows: int | None = None,
        dtype: type = np.float32,
        n_threads: int | None = None,
        train_thresholds: bool = True,
        backend: str = "auto",
        prune: float = 1e-7,
    ) -> None:
        self.structure = structure
        self.dtype = dtype
        self.train_thresholds = train_thresholds
        self.backend = backend
        self.prune = prune
        boundary = structure.threshold if structure.use_float else structure.threshold + 0.5
        self.t0 = boundary.copy()
        self.tau = np.maximum(temperature * feature_scale[structure.feature], 1e-9)
        self.trainable = ~structure.is_categorical
        # Each batch holds ~10 (n_nodes, batch) arrays: keep one near 2e7 cells.
        if batch_rows is None:
            batch_rows = int(min(512, max(32, 2e7 // max(structure.n_nodes, 1))))
        self.batch_rows = batch_rows
        self.n_threads = n_threads
        self.leaf_value = structure.leaf_value.copy()
        self.threshold = self.t0.copy()
        s = structure
        # Depth levels (roots first) and the leaf slot of each side.
        depth = np.full(s.n_nodes, -1, dtype=np.int64)
        frontier = np.asarray(s.roots, dtype=np.int64)
        levels = []
        d = 0
        while len(frontier):
            depth[frontier] = d
            levels.append(frontier)
            kids = s.children[frontier].ravel()
            frontier = kids[kids >= 0]
            d += 1
        self._levels = levels
        self._leaf_l = s.slot_to_leaf[:, 0]
        self._leaf_r = s.slot_to_leaf[:, 1]
        node_tree_output = np.zeros(s.n_nodes, dtype=np.int64)
        node_tree_output[s.leaf_node] = s.leaf_output
        # Every node has at least one leaf below it; propagate outputs up.
        for level in reversed(levels):
            for side in (0, 1):
                kid = s.children[level, side]
                has = kid >= 0
                node_tree_output[level[has]] = node_tree_output[kid[has]]
        self._node_output = node_tree_output

    # Arrays below are node-major, ``(n_nodes, batch)``, so per-level
    # gathers and scatters touch contiguous rows.

    def _branch(self, xt: np.ndarray, threshold: np.ndarray):
        """Left-branch probabilities ``(n_nodes, b)`` and the soft mask."""
        s = self.structure
        dt = self.dtype
        nan = np.isnan(xt)
        soft = self.trainable[:, None] & ~nan
        z = (threshold.astype(dt)[:, None] - np.where(nan, 0.0, xt)) / self.tau.astype(dt)[:, None]
        left = 0.5 * (1.0 + np.tanh(0.5 * z))
        if not soft.all():
            nodes = np.broadcast_to(np.arange(s.n_nodes)[:, None], xt.shape)
            left = np.where(soft, left, s.went_left(xt, nodes).astype(dt))
        return left, soft

    def _forward(self, matrix: np.ndarray, threshold: np.ndarray, leaf_value: np.ndarray):
        """Reach probabilities, branch probabilities and expected subtree values."""
        s = self.structure
        dt = self.dtype
        xt = np.ascontiguousarray(matrix[:, s.feature].T, dtype=dt)
        left, soft = self._branch(xt, threshold)
        right = 1.0 - left
        b = xt.shape[1]
        reach = np.zeros((s.n_nodes, b), dtype=dt)
        reach[s.roots] = 1.0
        for level in self._levels:
            for side, prob in ((0, left), (1, right)):
                kid = s.children[level, side]
                has = kid >= 0
                if has.any():
                    src = level[has]
                    reach[kid[has]] = reach[src] * prob[src]
        val = leaf_value.astype(dt)
        e_left = np.zeros((s.n_nodes, b), dtype=dt)
        e_right = np.zeros((s.n_nodes, b), dtype=dt)
        expected = np.zeros((s.n_nodes, b), dtype=dt)
        for level in reversed(self._levels):
            for side, target in ((0, e_left), (1, e_right)):
                kid = s.children[level, side]
                has = kid >= 0
                if has.any():
                    target[level[has]] = expected[kid[has]]
                if (~has).any():
                    slots = s.slot_to_leaf[level[~has], side]
                    target[level[~has]] = val[slots][:, None]
            expected[level] = left[level] * e_left[level] + right[level] * e_right[level]
        return reach, left, right, soft, e_left, e_right, expected

    def _raw_from_expected(self, expected: np.ndarray) -> np.ndarray:
        s = self.structure
        roots = expected[s.roots].astype(np.float64)
        raw = np.tile(s.baselines, (expected.shape[1], 1))
        for k in range(s.output_count):
            raw[:, k] += roots[s.tree_output == k].sum(axis=0)
        return raw

    def _raw_batch(self, matrix, threshold, leaf_value):
        return self._raw_from_expected(self._forward(matrix, threshold, leaf_value)[-1])

    def _map_batches(self, fn, n_rows: int):
        starts = list(range(0, n_rows, self.batch_rows))
        threads = self.n_threads
        if threads is None:
            import os

            threads = min(4, os.cpu_count() or 1)
        if threads <= 1 or len(starts) <= 1:
            return [fn(st, st + self.batch_rows) for st in starts]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(lambda st: fn(st, st + self.batch_rows), starts))

    def inv_tau(self) -> np.ndarray:
        """Per-node ``1 / tau`` for the native engine (categorical nodes are hard there anyway)."""
        return (1.0 / self.tau).astype(np.float32)

    def _native_ok(self, matrix: np.ndarray, threshold: np.ndarray) -> bool:
        # The engine routes on the trees' own thresholds, so moved thresholds stay in numpy.
        return np.array_equal(threshold, self.t0) and self.structure.use_native(self.backend, matrix)

    def raw_predict(self, matrix: np.ndarray, leaf_value=None, threshold=None) -> np.ndarray:
        leaf_value = self.leaf_value if leaf_value is None else leaf_value
        threshold = self.threshold if threshold is None else threshold
        if self._native_ok(matrix, threshold):
            return np.asarray(
                self.structure.native.soft_predict_raw(
                    np.ascontiguousarray(matrix), np.asarray(leaf_value, np.float64), self.inv_tau(), self.prune
                )
            )
        parts = self._map_batches(
            lambda a, b: self._raw_batch(matrix[a:b], threshold, leaf_value), matrix.shape[0]
        )
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, self.structure.output_count))

    def _loss_grad_batch(self, matrix, y, w, objective, threshold, leaf_value):
        s = self.structure
        dt = self.dtype
        reach, left, right, soft, e_left, e_right, expected = self._forward(matrix, threshold, leaf_value)
        loss, g = _loss_and_grad(objective, self._raw_from_expected(expected), y, w)
        gt_rows = np.ascontiguousarray(g.T, dtype=dt)  # (K, b)
        if s.output_count == 1:
            weighted = reach * gt_rows[0][None, :]
        else:
            weighted = reach * gt_rows[self._node_output]
        gv = np.zeros(s.n_leaves)
        has_l = self._leaf_l >= 0
        has_r = self._leaf_r >= 0
        gv[self._leaf_l[has_l]] += np.einsum("ij,ij->i", weighted[has_l], left[has_l], dtype=np.float64)
        gv[self._leaf_r[has_r]] += np.einsum("ij,ij->i", weighted[has_r], right[has_r], dtype=np.float64)
        weighted *= e_left - e_right
        weighted *= left
        weighted *= right
        weighted[~soft] = 0.0
        gt = weighted.sum(axis=1, dtype=np.float64) / self.tau
        return loss, gv, gt

    def fit(
        self,
        matrix: np.ndarray,
        y: np.ndarray,
        objective: str,
        lam: float,
        *,
        lam_threshold: float | None = None,
        sample_weight: np.ndarray | None = None,
        max_iter: int = 100,
        penalty: str = "leaf_size",
        z=None,
        init: np.ndarray | None = None,
    ) -> "SoftEnsemble":
        """Tune leaf values and thresholds jointly (L-BFGS on the full batch).

        ``init`` warm-starts the leaf values (the leaf-only refit is convex,
        so it only changes the number of iterations).
        """
        from scipy.optimize import minimize

        s = self.structure
        lam_t = lam if lam_threshold is None else lam_threshold
        w = np.ones(matrix.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
        v0, t0, n_leaves = s.leaf_value, self.t0, s.n_leaves
        # Same per-leaf scaling as the hard refit; a threshold's weight is
        # the number of training rows that reach its node.
        z = s.leaf_matrix(matrix) if z is None else z
        leaf_w = leaf_penalty_weights(z, w, penalty)
        pen_v = lam * leaf_w
        if init is not None:
            self.leaf_value = np.asarray(init, dtype=np.float64).copy()
        if not self.train_thresholds and self._native_ok(matrix, self.threshold):
            values, n_iter, _ = s.native.soft_refit_leaves(
                np.ascontiguousarray(matrix), np.asarray(y, np.float64), w, objective, self.inv_tau(),
                np.asarray(v0, np.float64), np.asarray(pen_v, np.float64), int(max_iter), self.prune,
                None if init is None else np.asarray(self.leaf_value, np.float64),
            )
            self.leaf_value = np.asarray(values)
            self.n_iter_ = int(n_iter)
            return self
        # Threshold weights (rows reaching each node) only matter on this path.
        if penalty == "uniform":
            node_w = np.ones(s.n_nodes)
        else:
            node_w = np.maximum(np.asarray((s.m_left + s.m_right) @ np.asarray(z.T @ w, float)), 1.0)
        pen_t = lam_t * node_w
        train_t = self.trainable

        def fun(theta: np.ndarray):
            v = theta[:n_leaves]
            t = theta[n_leaves:]
            parts = self._map_batches(
                lambda a, b: self._loss_grad_batch(matrix[a:b], y[a:b], w[a:b], objective, t, v),
                matrix.shape[0],
            )
            total = sum(p[0] for p in parts)
            gv = np.sum([p[1] for p in parts], axis=0)
            gt = np.sum([p[2] for p in parts], axis=0)
            dv = v - v0
            dt = np.where(train_t, (t - t0) / self.tau, 0.0)
            total += 0.5 * float(dv @ (pen_v * dv)) + 0.5 * float(dt @ (pen_t * dt))
            gv = gv + pen_v * dv
            gt = np.where(train_t, gt + pen_t * dt / self.tau, 0.0)
            return total, np.concatenate([gv, gt])

        if not self.train_thresholds:
            fixed_t = self.threshold.copy()

            def fun_leaves(v: np.ndarray):
                total, grad = fun(np.concatenate([v, fixed_t]))
                return total, grad[:n_leaves]

            res = minimize(fun_leaves, self.leaf_value.copy(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
            self.leaf_value = res.x.copy()
            self.n_iter_ = int(res.nit)
            return self
        theta0 = np.concatenate([self.leaf_value, self.threshold])
        res = minimize(fun, theta0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
        self.leaf_value = res.x[:n_leaves].copy()
        self.threshold = res.x[n_leaves:].copy()
        self.n_iter_ = int(res.nit)
        return self


def feature_scales(matrix: np.ndarray) -> np.ndarray:
    """Robust per-feature scale (IQR / 1.349, falling back to std, then 1)."""
    with np.errstate(all="ignore"):
        q75, q25 = np.nanpercentile(matrix, [75, 25], axis=0)
        scale = (q75 - q25) / 1.349
        std = np.nanstd(matrix, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, std)
    return np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)


# ── Estimators ───────────────────────────────────────────────────────────

# Leaf / soft lambdas are relative to each leaf's row count; tree lambdas are in rows.
_DEFAULT_LEAF_LAMBDAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
_DEFAULT_TREE_LAMBDAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
_DEFAULT_TEMPERATURES = (0.05, 0.1, 0.2, 0.4)
_MODES = ("leaves", "soft", "trees")


class _RefitBase:
    _task = "regression"

    def __init__(
        self,
        base_estimator: Any = None,
        *,
        mode: str = "soft",
        lambdas: Sequence[float] | None = None,
        temperatures: Sequence[float] = _DEFAULT_TEMPERATURES,
        validation_fraction: float = 0.2,
        min_improvement: float = 0.005,
        max_iter: int = 300,
        n_threads: int | None = None,
        train_thresholds: bool = False,
        backend: str = "auto",
        max_refit_leaves: int | None = 500_000,
        random_state: int = 0,
    ) -> None:
        self.base_estimator = base_estimator
        self.backend = backend
        self.max_refit_leaves = max_refit_leaves
        self.n_threads = n_threads
        self.train_thresholds = train_thresholds
        self.mode = mode
        self.lambdas = lambdas
        self.temperatures = temperatures
        self.validation_fraction = validation_fraction
        self.min_improvement = min_improvement
        self.max_iter = max_iter
        self.random_state = random_state

    # sklearn-style params
    def get_params(self, deep: bool = False) -> dict:
        return {
            "base_estimator": self.base_estimator,
            "mode": self.mode,
            "lambdas": self.lambdas,
            "temperatures": self.temperatures,
            "validation_fraction": self.validation_fraction,
            "min_improvement": self.min_improvement,
            "max_iter": self.max_iter,
            "n_threads": self.n_threads,
            "train_thresholds": self.train_thresholds,
            "backend": self.backend,
            "max_refit_leaves": self.max_refit_leaves,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _new_base(self):
        if self.base_estimator is None:
            return self._default_base()
        cls = type(self.base_estimator)
        return cls(**self.base_estimator.get_params())

    def _default_base(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _split(self, y: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        n_val = max(1, int(round(self.validation_fraction * n)))
        if self._task == "classification":
            val = []
            for label in np.unique(y):
                idx = np.nonzero(y == label)[0]
                rng.shuffle(idx)
                # Keep at least one row of every class for the inner model.
                k = min(int(round(self.validation_fraction * len(idx))), len(idx) - 1)
                val.extend(idx[: max(k, 0)])
            val = np.asarray(sorted(val), dtype=np.int64)
        else:
            val = np.sort(rng.permutation(n)[:n_val])
        mask = np.ones(n, dtype=bool)
        mask[val] = False
        return np.nonzero(mask)[0], val

    def _lambda_grid(self) -> list[float]:
        if self.lambdas is not None:
            return [float(x) for x in self.lambdas]
        grid = _DEFAULT_TREE_LAMBDAS if self.mode == "trees" else _DEFAULT_LEAF_LAMBDAS
        return list(grid)

    def _apply(
        self, structure, matrix, y_enc, objective, candidate, sample_weight, z=None, scale=None, init=None
    ) -> dict:
        """Fit one candidate on ``matrix``; returns a picklable state for :meth:`_predict_state`.

        ``init`` warm-starts the leaf values of a "leaves" or "soft" candidate.
        """
        kind, lam, temp = candidate
        if kind == "base":
            return {"kind": "hard", "leaf_value": structure.leaf_value.copy()}
        if kind in ("leaves", "trees"):
            z = structure.leaf_matrix(matrix) if z is None else z
            if kind == "leaves":
                values = refit_leaf_values(
                    structure, z, y_enc, objective, lam, max_iter=self.max_iter,
                    sample_weight=sample_weight, matrix=matrix, backend=self.backend, init=init,
                )
            else:
                values = refit_tree_scales(
                    structure, z, y_enc, objective, lam, max_iter=self.max_iter, sample_weight=sample_weight
                )
            return {"kind": "hard", "leaf_value": values}
        if kind == "soft":
            scale = feature_scales(matrix) if scale is None else scale
            soft = SoftEnsemble(
                structure, scale, temp, n_threads=self.n_threads, train_thresholds=self.train_thresholds,
                backend=self.backend,
            ).fit(
                matrix, y_enc, objective, lam, max_iter=min(self.max_iter, 100), z=z,
                sample_weight=sample_weight, init=init,
            )
            return {
                "kind": "soft", "leaf_value": soft.leaf_value, "threshold": soft.threshold,
                "scale": scale, "temperature": temp,
            }
        raise ValueError(f"unknown candidate {candidate!r}")

    def _predict_state(self, structure, matrix, state: dict) -> np.ndarray:
        if state["kind"] == "hard":
            return structure.raw_predict(matrix, state["leaf_value"])
        soft = SoftEnsemble(
            structure, state["scale"], state["temperature"], n_threads=self.n_threads, backend=self.backend
        )
        return soft.raw_predict(matrix, state["leaf_value"], state["threshold"])

    #: Base-model fit kwargs that hold one entry per training row.
    _PER_ROW_FIT_PARAMS = frozenset(
        {"sample_weight", "group", "time_index", "categorical_feature_values", "factor_exposures"}
    )

    @classmethod
    def _slice_fit_params(cls, params: dict, idx: np.ndarray) -> dict:
        """Row-subset fit kwargs: the known per-row ones are sliced, the rest pass through."""
        out = {}
        for key, value in params.items():
            if value is None:
                out[key] = value
            elif key == "categorical_feature_values_list":
                out[key] = [[col[i] for i in idx] for col in value]
            elif key in cls._PER_ROW_FIT_PARAMS:
                out[key] = np.asarray(value)[idx]
            else:
                out[key] = value
        return out

    def fit(self, X: Any, y: Any, **fit_params: Any):
        """Fit the base model, choose the refit on a holdout, then refit on all rows.

        ``fit_params`` go to the base model's ``fit`` (sliced to the selection
        rows where they are per-row, e.g. ``categorical_feature_values_list``).
        ``sample_weight`` also weights the refit loss.
        """
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {self.mode!r}")
        start = time.perf_counter()
        X = np.asarray(X, dtype=np.float64) if not hasattr(X, "iloc") else X
        y_raw = np.asarray(y)
        y_enc = self._encode_targets(y_raw)
        train_idx, val_idx = self._split(y_enc)
        take = (lambda idx: X.iloc[idx]) if hasattr(X, "iloc") else (lambda idx: X[idx])

        # 1. Selection on an internal holdout.
        n_rows = len(y_raw)
        weight = fit_params.get("sample_weight")
        weight = np.ones(n_rows) if weight is None else np.asarray(weight, dtype=np.float64)
        w_train = weight[train_idx]
        inner = self._new_base()
        inner.fit(take(train_idx), y_raw[train_idx], **self._slice_fit_params(fit_params, train_idx))
        inner_structure = TreeStructure.from_model(inner)
        objective = self._objective(inner_structure)
        m_train = inner._predictor_input_matrix(take(train_idx))
        m_val = inner._predictor_input_matrix(take(val_idx))
        z_train = inner_structure.leaf_matrix(m_train)
        scale = feature_scales(m_train)
        y_tr, y_va = y_enc[train_idx], y_enc[val_idx]
        base_key = ("base", math.inf, None)
        scores = {base_key: _mean_loss(objective, inner_structure.raw_predict(m_val), y_va)}
        self.skipped_reason_ = None
        if self.max_refit_leaves is not None and inner_structure.n_leaves > self.max_refit_leaves:
            # Refit cost grows with rows x leaves; keep the plain model instead.
            self.skipped_reason_ = (
                f"{inner_structure.n_leaves} leaves exceed max_refit_leaves={self.max_refit_leaves}"
            )

        def _score(cand, init=None):
            state = self._apply(
                inner_structure, m_train, y_tr, objective, cand, w_train, z=z_train, scale=scale, init=init
            )
            score = _mean_loss(objective, self._predict_state(inner_structure, m_val, state), y_va)
            return score, state["leaf_value"]

        hard_kind = "trees" if self.mode == "trees" else "leaves"
        lams = [] if self.skipped_reason_ else self._lambda_grid()
        # Leaf refits are convex, so each one warm-starts from its neighbour:
        # strongest shrinkage first (closest to the boosted values), then down.
        hard_scores, hard_values, prev = {}, {}, None
        for lam in sorted(lams, reverse=True):
            cand = (hard_kind, lam, None)
            hard_scores[cand], hard_values[lam] = _score(cand, init=prev if hard_kind == "leaves" else None)
            prev = hard_values[lam]
        for lam in lams:  # keep the grid's order for ties
            scores[(hard_kind, lam, None)] = hard_scores[(hard_kind, lam, None)]
        if self.mode == "soft" and lams:
            # Soft refits are costly: reuse the best hard-refit strength.
            hard = {k: v for k, v in scores.items() if k[0] == "leaves"}
            lam_star = min(hard, key=hard.get)[1] if min(hard.values()) < scores[base_key] else max(lams)
            prev = hard_values[lam_star]
            for temp in self.temperatures:
                cand = ("soft", lam_star, float(temp))
                scores[cand], prev = _score(cand, init=prev)
        base_score = scores[base_key]
        best = min(scores, key=scores.get)
        if best[0] != "base" and scores[best] > base_score * (1.0 - self.min_improvement):
            best = base_key
        self.selection_scores_ = {self._label(k): v for k, v in scores.items()}
        self.selected_ = self._label(best)
        selection_seconds = time.perf_counter() - start

        # 2. Final: base on all rows, chosen refit on all rows.
        self.base_model_ = self._new_base()
        self.base_model_.fit(X, y_raw, **fit_params)
        self.structure_ = TreeStructure.from_model(self.base_model_)
        if (
            best != base_key
            and self.max_refit_leaves is not None
            and self.structure_.n_leaves > self.max_refit_leaves
        ):
            # The all-rows model can grow past the cap the holdout model met.
            self.skipped_reason_ = (
                f"{self.structure_.n_leaves} leaves exceed max_refit_leaves={self.max_refit_leaves}"
            )
            best = base_key
            self.selected_ = self._label(best)
        matrix = self.base_model_._predictor_input_matrix(X)
        self.refit_state_ = self._apply(self.structure_, matrix, y_enc, objective, best, weight)
        self.objective_ = objective
        self.fit_timing_ = {
            "selection_seconds": selection_seconds,
            "total_seconds": time.perf_counter() - start,
        }
        return self

    @staticmethod
    def _label(candidate: tuple) -> str:
        kind, lam, temp = candidate
        if kind == "base":
            return "base"
        if kind == "soft":
            return f"soft(lambda={lam:g},temperature={temp:g})"
        return f"{kind}(lambda={lam:g})"

    def decision_function(self, X: Any) -> np.ndarray:
        matrix = self.base_model_._predictor_input_matrix(X)
        if self.structure_.native is None and self.backend != "numpy":
            # e.g. after unpickling: reattach the base model's native handle
            handle = self.base_model_._ensure_native_predictor_handle()
            if callable(getattr(handle, "soft_refit_leaves", None)):
                self.structure_.native = handle
        raw = self._predict_state(self.structure_, matrix, self.refit_state_)
        return raw[:, 0] if raw.shape[1] == 1 else raw


class RefitGBMRegressor(_RefitBase):
    """AlloyGBM regressor with a joint refit stage (experimental).

    Parameters
    ----------
    base_estimator : GBMRegressor, optional
        Unfitted base model whose parameters are reused (default
        ``GBMRegressor()``). Must use squared error.
    mode : {"leaves", "soft", "trees"}
        Which continuous parts are refit (see module docstring).
    lambdas : sequence of float
        Candidate shrinkage strengths toward the boosted values. For
        ``mode="leaves"`` and ``"soft"`` each leaf's penalty is lambda times
        its training row count; for ``mode="trees"`` it is in units of
        training rows (summed loss).
    temperatures : sequence of float
        Candidate soft-split temperatures (``mode="soft"`` only), as a
        fraction of each feature's robust scale.
    validation_fraction : float
        Share of training rows held out to choose the settings.
    min_improvement : float
        Relative holdout gain a refit needs over the plain model to be kept.
    train_thresholds : bool
        Also tune split thresholds in soft mode (numpy only; slower, and no
        better in our tuning runs).
    backend : {"auto", "native", "numpy"}
        Where the refit runs; "auto" uses the Rust engine when available.
    max_refit_leaves : int or None
        Keep the plain model (``skipped_reason_`` says why) when the base
        ensemble has more leaves than this; refit cost grows with rows x
        leaves. ``None`` removes the cap.
    """

    _task = "regression"

    def _default_base(self):
        from alloygbm import GBMRegressor

        return GBMRegressor()

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64)

    def _objective(self, structure: TreeStructure) -> str:
        objective = getattr(self.base_estimator, "objective", "squared_error") if self.base_estimator is not None else "squared_error"
        if objective not in ("squared_error", None):
            raise NotImplementedError("RefitGBMRegressor supports squared error only")
        return "squared"

    def predict(self, X: Any) -> np.ndarray:
        return self.decision_function(X)


class RefitGBMClassifier(_RefitBase):
    """AlloyGBM classifier with a joint refit stage (experimental).

    Same parameters as :class:`RefitGBMRegressor`; the base must be a
    ``GBMClassifier``. Binary log-loss and multiclass softmax are supported.
    """

    _task = "classification"

    def _default_base(self):
        from alloygbm import GBMClassifier

        return GBMClassifier()

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        self.classes_, encoded = np.unique(y, return_inverse=True)
        return encoded.astype(np.float64)

    def _objective(self, structure: TreeStructure) -> str:
        return "logistic" if structure.output_count == 1 else "softmax"

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self.decision_function(X)
        if raw.ndim == 1:
            p = 0.5 * (1.0 + np.tanh(0.5 * raw))
            return np.column_stack([1.0 - p, p])
        m = raw.max(axis=1, keepdims=True)
        e = np.exp(raw - m)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
