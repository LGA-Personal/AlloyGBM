"""One-vs-rest out-of-fold target encoding for multiclass categorical columns.

A single target-encoded column cannot serve a nominal multiclass label: the
mean of the class index puts the classes in an arbitrary order. Instead each
target-encoded categorical column becomes ``K`` numeric columns, one per class,
holding the smoothed rate of that class within the category.

Training rows are encoded out of fold (the row's own label never reaches its
value), and inference uses statistics from every training row. The fold
assignment and smoothing follow ``crates/categorical`` (``out_of_fold_assignment``
and ``smoothed_target_encoding``) so both paths behave alike.

Layout: the categorical column keeps its position and holds class 0's
encoding; classes ``1..K-1`` are appended after the original columns, feature
by feature. The state is a plain dict so it pickles and serializes to JSON.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)


def _splitmix64(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z + _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _MIX_1
        z = (z ^ (z >> np.uint64(27))) * _MIX_2
        return z ^ (z >> np.uint64(31))


def out_of_fold_assignment(row_count: int, folds: int, seed: int) -> np.ndarray:
    """Balanced, seeded fold per row; matches the Rust encoder."""
    rows = np.arange(row_count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        keys = _splitmix64(np.uint64(seed & 0xFFFFFFFFFFFFFFFF) ^ (rows * _GOLDEN))
    order = np.lexsort((rows, keys))
    assignment = np.empty(row_count, dtype=np.int64)
    assignment[order] = np.arange(row_count, dtype=np.int64) % folds
    return assignment


def _smoothed(prior, category_sum, category_count, smoothing, min_samples_leaf):
    """Vectorized ``smoothed_target_encoding`` (prior broadcasts)."""
    prior = np.broadcast_to(prior, np.shape(category_sum)).astype(np.float64)
    count = np.asarray(category_count, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, category_sum / np.maximum(count, 1.0), prior)
        if smoothing == 0.0:
            encoded = mean
        else:
            weight = count / (count + smoothing)
            encoded = weight * mean + (1.0 - weight) * prior
    small = (count == 0) | (count < min_samples_leaf)
    return np.where(small, prior, encoded)


def fit_feature(
    values: Sequence[str],
    labels: np.ndarray,
    n_classes: int,
    *,
    folds: int,
    seed: int,
    smoothing: float,
    min_samples_leaf: int,
) -> tuple[np.ndarray, dict]:
    """Encode one categorical column. Returns ``(train_encodings, feature_state)``.

    ``train_encodings`` has shape ``(n_rows, n_classes)`` and is out of fold.
    """
    categories, codes = np.unique(
        np.asarray(values, dtype=object).astype(str), return_inverse=True
    )
    n_rows = len(codes)
    n_categories = len(categories)
    onehot = np.zeros((n_rows, n_classes), dtype=np.float64)
    onehot[np.arange(n_rows), labels] = 1.0

    cat_sum = np.zeros((n_categories, n_classes))
    np.add.at(cat_sum, codes, onehot)
    cat_count = np.bincount(codes, minlength=n_categories).astype(np.float64)
    prior = onehot.mean(axis=0) if n_rows else np.zeros(n_classes)

    # More folds than rows only adds empty folds; cap them so a large
    # ``folds`` cannot drive large allocations (matches the Rust encoder).
    folds = min(int(folds), max(n_rows, 2))
    fold = out_of_fold_assignment(n_rows, folds, seed)
    fold_sum = np.zeros((folds, n_classes))
    np.add.at(fold_sum, fold, onehot)
    fold_count = np.bincount(fold, minlength=folds).astype(np.float64)
    # Only the (fold, category) pairs that occur are kept, so memory stays
    # linear in the row count however many folds or categories there are.
    _, cell = np.unique(
        fold.astype(np.int64) * n_categories + codes, return_inverse=True
    )
    n_cells = int(cell.max()) + 1 if n_rows else 0
    cell_sum = np.zeros((n_cells, n_classes))
    np.add.at(cell_sum, cell, onehot)
    cell_count = np.bincount(cell, minlength=n_cells).astype(np.float64)

    out_count = fold_count.sum() - fold_count[fold]
    with np.errstate(invalid="ignore", divide="ignore"):
        prior_out = np.where(
            out_count[:, None] > 0,
            (fold_sum.sum(axis=0) - fold_sum[fold])
            / np.maximum(out_count, 1.0)[:, None],
            0.0,
        )
    train = _smoothed(
        prior_out,
        cat_sum[codes] - cell_sum[cell],
        (cat_count[codes] - cell_count[cell])[:, None],
        smoothing,
        min_samples_leaf,
    ).astype(np.float32)

    full = _smoothed(
        prior[None, :], cat_sum, cat_count[:, None], smoothing, min_samples_leaf
    )
    state = {
        "categories": {
            str(c): [float(v) for v in row] for c, row in zip(categories, full)
        },
        "unknown": [float(v) for v in prior],
    }
    return train, state


# ── Mapping columns at validation / prediction time ──────────────────────


def _numeric_lookup(categories: dict) -> dict[float, str] | None:
    keyed: dict[float, str] = {}
    for category in categories:
        try:
            value = float(category)
        except (ValueError, OverflowError):
            return None
        if math.isfinite(value):
            keyed[value] = category
    return keyed or None


def _encode_column(column: object, feature: dict, is_string: bool) -> np.ndarray:
    """``(n_rows, K)`` encodings for one column, using the inference statistics.

    String-like columns are looked up by their string form, as at fit time.
    Numeric columns follow the target-encoding predict convention: a value
    matches a category with the same number; otherwise value ``k`` is the
    ``k``-th training category in sorted order. NaN uses the ``"nan"``
    category when training saw one; unseen categories get the class priors.
    """
    categories = feature["categories"]
    names = sorted(categories)
    table = np.asarray(
        [categories[name] for name in names] + [feature["unknown"]], dtype=np.float32
    )
    unknown_row = len(names)
    index_of = {name: i for i, name in enumerate(names)}

    if is_string:
        keyed = _numeric_lookup(categories)

        def row_for(value: object) -> int:
            label = str(value)
            if label in index_of:
                return index_of[label]
            if keyed is not None:
                # A float-valued category column ("3.0") against labels "3".
                try:
                    number = float(label)
                except (ValueError, OverflowError):
                    return unknown_row
                if number in keyed:
                    return index_of[keyed[number]]
            return unknown_row

        rows = np.asarray([row_for(v) for v in column], dtype=np.int64)
        return table[rows]

    values = _float_values(column)
    rows = np.full(values.shape, unknown_row, dtype=np.int64)
    if "nan" in index_of:
        rows[np.isnan(values)] = index_of["nan"]
    finite = np.isfinite(values)
    keyed = _numeric_lookup(categories)
    if keyed is not None:
        uniques, inverse = np.unique(values[finite], return_inverse=True)
        lookup = np.asarray(
            [
                index_of[keyed[float(v)]] if float(v) in keyed else unknown_row
                for v in uniques
            ],
            dtype=np.int64,
        )
        rows[finite] = lookup[inverse]
    else:
        codes = np.where(finite, values, -1.0)
        valid = (
            finite & (codes >= 0) & (codes < len(names)) & (codes == np.floor(codes))
        )
        rows[valid] = codes[valid].astype(np.int64)
    return table[rows]


def encode_values(values: Sequence[object], feature: dict) -> np.ndarray:
    """``(n_rows, K)`` encodings for explicit category values (looked up by string)."""
    return _encode_column(list(values), feature, is_string=True)


def _float_values(column: object) -> np.ndarray:
    """Column as float64, with pandas nullable NA as NaN."""
    to_numpy = getattr(column, "to_numpy", None)
    if callable(to_numpy):
        try:
            return np.asarray(to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
        except TypeError:
            pass
    return np.asarray(column, dtype=np.float64)


def _is_string_column(column: object) -> bool:
    dtype = getattr(column, "dtype", None)
    if dtype is not None:
        # Anything but a plain numeric column is looked up by label: category,
        # object, and pandas string dtypes such as pandas 3's default "str".
        return str(dtype) == "category" or getattr(dtype, "kind", None) not in (
            "i",
            "u",
            "f",
        )
    return any(isinstance(v, str) for v in column)


def expand(X: object, state: dict, encodings: list[np.ndarray] | None = None) -> object:
    """Return ``X`` with each encoded column replaced and its extra columns appended.

    With ``encodings`` (the out-of-fold training values, one ``(n, K)`` array
    per feature in ``state["features"]`` order) those are used; otherwise each
    column is mapped with the inference statistics.
    """
    features = state["features"]
    n_input = int(state["n_input_features"])

    def column_encodings(get_column) -> list[np.ndarray]:
        if encodings is not None:
            return encodings
        out = []
        for feature in features:
            column = get_column(int(feature["index"]))
            out.append(_encode_column(column, feature, _is_string_column(column)))
        return out

    if hasattr(X, "columns") and hasattr(X, "iloc"):
        if len(X.columns) != n_input:
            raise ValueError(
                f"X has {len(X.columns)} features, but the model is expecting {n_input} features as input"
            )
        encoded = column_encodings(lambda i: X.iloc[:, i])
        out = X.copy()
        extra = {}
        used = {str(c) for c in X.columns}
        for feature, values in zip(features, encoded):
            index = int(feature["index"])
            out[out.columns[index]] = values[:, 0]
            base = str(X.columns[index])
            for k in range(1, values.shape[1]):
                name = f"{base}__class{k}_te"
                while name in used:
                    name += "_"
                used.add(name)
                extra[name] = values[:, k]
        if extra:
            import pandas as pd

            out = pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)
        return out

    if (
        hasattr(X, "shape")
        and hasattr(X, "dtype")
        and len(getattr(X, "shape", ())) == 2
    ):
        if X.shape[1] != n_input:
            raise ValueError(
                f"X has {X.shape[1]} features, but the model is expecting {n_input} features as input"
            )
        is_object = X.dtype == object
        encoded = column_encodings(lambda i: X[:, i])
        arr = np.array(X, dtype=object if is_object else np.float64, copy=True)
        extras = []
        for feature, values in zip(features, encoded):
            arr[:, int(feature["index"])] = values[:, 0]
            extras.append(values[:, 1:])
        if extras:
            arr = np.hstack([arr] + [e.astype(arr.dtype) for e in extras])
        return arr

    rows = [list(row) for row in X]  # type: ignore[union-attr]
    if rows and len(rows[0]) != n_input:
        raise ValueError(
            f"X has {len(rows[0])} features, but the model is expecting {n_input} features as input"
        )
    encoded = column_encodings(lambda i: [row[i] for row in rows])
    for r, row in enumerate(rows):
        for feature, values in zip(features, encoded):
            row[int(feature["index"])] = float(values[r, 0])
        for values in encoded:
            row.extend(float(v) for v in values[r, 1:])
    return rows


def extra_column_sources(state: dict) -> list[int]:
    """Source feature index of each appended column, in order."""
    sources = []
    for feature in state["features"]:
        sources.extend([int(feature["index"])] * (int(state["n_classes"]) - 1))
    return sources


def fold_attributions(
    values: np.ndarray, state: dict, axes: tuple[int, ...]
) -> np.ndarray:
    """Add each appended column's attribution to its source column and drop it."""
    n_input = int(state["n_input_features"])
    out = np.asarray(values, dtype=np.float64).copy()
    for axis in axes:
        moved = np.moveaxis(out, axis, 0)
        for offset, source in enumerate(extra_column_sources(state)):
            moved[source] += moved[n_input + offset]
        out = np.moveaxis(moved[:n_input], 0, axis)
    return out
