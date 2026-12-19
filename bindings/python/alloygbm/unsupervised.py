"""Experimental unsupervised stage that runs before the supervised booster.

The idea: before boosting on the labels, learn the structure of the feature
table itself and hand that structure to the booster as extra columns. Labels
never enter the unsupervised stage, so it may also use rows that have no
label (the test rows, or any other unlabeled pool), which is the tree-model
analogue of pretraining.

Two pieces:

- :class:`ColumnResidualStage`, the default stage. For each numeric column
  ``j`` with enough distinct values it fits small AlloyGBM regressors that
  predict ``z_j`` (a rank-Gauss transform of ``x_j``) from all the other
  columns, cross-fitted over ``n_folds`` so no row's own value feeds its own
  prediction. It emits, per kept column, the prediction ``zhat_j`` (a
  denoised value, useful when columns are noisy views of a shared latent
  factor) and the residual ``r_j = z_j - zhat_j`` (how surprising ``x_j`` is
  given the rest of the row, an oblique direction that axis-aligned trees
  struggle to build from raw columns), plus one aggregate ``surprise`` column.
  Columns the others barely predict (``R^2 < min_r2``) carry no structure and
  are skipped; columns that are near-deterministic functions of the others
  (``R^2 > max_r2``) are skipped too, because their residual is mostly the
  column model's own error and measurably hurts the booster.

- :class:`UnsupervisedStageModel`, an opt-in meta-estimator that wraps any
  AlloyGBM estimator (or any scikit-learn style estimator), fits the stage on
  ``X`` plus optional ``X_unlabeled``, appends the stage columns and fits the
  booster. With ``gate=True`` (the default) it also fits the booster on the
  raw columns and keeps whichever scores better on validation rows, so the
  stage is only used where it helps.

Stage protocol (to plug in other stages, for example one built on a tabular
foundation model's embeddings): an object with
``fit_transform(X, X_unlabeled=None) -> (F, F_unlabeled)`` and
``transform(X) -> F`` where ``X`` is a 2-D float array and ``F`` a 2-D float
array with one row per input row. ``F`` for the rows passed to
``fit_transform`` must be out-of-fold (or otherwise not fitted on that row's
own values) so training rows and new rows see features of the same quality.
A stage must never receive labels; a stage that needs labels is stacking and
needs its own cross-fitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["ColumnResidualStage", "UnsupervisedStageModel"]

_STAGE_EMITS = ("pred", "resid", "surprise")


def _ndtri(q: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import ndtri

        return ndtri(q)
    except ImportError:  # pragma: no cover - scipy is optional
        from statistics import NormalDist

        inv = NormalDist().inv_cdf
        return np.array([inv(float(v)) for v in q.ravel()]).reshape(q.shape)


def _rank_gauss(sorted_vals: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Map values to normal scores using the fitted empirical CDF; NaN stays NaN."""
    out = np.full(col.shape, np.nan, dtype=np.float64)
    ok = ~np.isnan(col)
    n = sorted_vals.shape[0]
    if n < 2 or not ok.any():
        out[ok] = 0.0
        return out
    lo = np.searchsorted(sorted_vals, col[ok], side="left")
    hi = np.searchsorted(sorted_vals, col[ok], side="right")
    q = np.clip((lo + hi) / (2.0 * n), 0.5 / n, 1.0 - 0.5 / n)
    out[ok] = _ndtri(q)
    return out


def _as_float_matrix(X: object) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be a 2-D array")
    return arr


class ColumnResidualStage:
    """Cross-fitted self-prediction features (see the module docstring).

    Parameters
    ----------
    n_folds : int
        Cross-fitting folds. Every input row's features come from models that
        did not see that row.
    max_targets : int
        At most this many columns are modelled; when there are more
        candidates, the ones with the highest mean absolute rank correlation
        to the other columns are kept.
    min_r2, max_r2 : float
        Keep a column only if its out-of-fold R^2 is in ``[min_r2, max_r2]``.
    min_unique : int
        Columns with fewer distinct non-missing values are not modelled
        (they still feed the other columns' models).
    emit : tuple of {"pred", "resid", "surprise"}
        Which features to emit.
    n_estimators, learning_rate, max_depth : column-model settings
        Each column model is a small manual-policy ``GBMRegressor``.
    seed, n_jobs : int
    """

    def __init__(
        self,
        n_folds: int = 5,
        max_targets: int = 32,
        min_r2: float = 0.05,
        max_r2: float = 0.95,
        min_unique: int = 8,
        emit: tuple[str, ...] = _STAGE_EMITS,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 4,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> None:
        if int(n_folds) < 2:
            raise ValueError("n_folds must be >= 2")
        if int(max_targets) < 1:
            raise ValueError("max_targets must be >= 1")
        if not (0.0 <= float(min_r2) <= float(max_r2)):
            raise ValueError("need 0 <= min_r2 <= max_r2")
        bad = [e for e in emit if e not in _STAGE_EMITS]
        if bad or not emit:
            raise ValueError(f"emit must be a non-empty subset of {_STAGE_EMITS}")
        self.n_folds = int(n_folds)
        self.max_targets = int(max_targets)
        self.min_r2 = float(min_r2)
        self.max_r2 = float(max_r2)
        self.min_unique = int(min_unique)
        self.emit = tuple(emit)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)

    def _column_model(self, salt: int) -> Any:
        from .regressor import GBMRegressor

        return GBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            training_policy="manual",
            seed=self.seed + salt,
            n_jobs=self.n_jobs,
        )

    def _candidates(self, A: np.ndarray) -> list[int]:
        d = A.shape[1]
        cand = []
        for j in range(d):
            col = A[:, j]
            if np.unique(col[~np.isnan(col)]).shape[0] >= self.min_unique:
                cand.append(j)
        if len(cand) > self.max_targets:
            Z = np.column_stack(
                [_rank_gauss(np.sort(A[~np.isnan(A[:, j]), j]), A[:, j]) for j in range(d)]
            )
            C = np.abs(np.corrcoef(np.nan_to_num(Z).T))
            C = np.nan_to_num(C)
            np.fill_diagonal(C, 0.0)
            score = C[cand].mean(axis=1)
            order = np.argsort(-score, kind="stable")[: self.max_targets]
            cand = sorted(cand[i] for i in order)
        return cand

    def fit_transform(
        self, X: object, X_unlabeled: object | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Fit on ``X`` (plus unlabeled rows) and return out-of-fold features.

        Returns ``(F, F_unlabeled)``; ``F_unlabeled`` is ``None`` when no
        unlabeled rows were given.
        """
        X = _as_float_matrix(X)
        n_lab = X.shape[0]
        A = X
        if X_unlabeled is not None:
            U = _as_float_matrix(X_unlabeled)
            if U.shape[1] != X.shape[1]:
                raise ValueError("X_unlabeled must have the same number of columns as X")
            A = np.vstack([X, U])
        n, d = A.shape
        if n < 2 * self.n_folds:
            raise ValueError("too few rows for the requested number of folds")
        self.n_features_in_ = d
        rng = np.random.default_rng(self.seed)
        folds = rng.permutation(np.arange(n) % self.n_folds)
        targets: list[int] = []
        sorted_vals: dict[int, np.ndarray] = {}
        models: dict[int, list[Any]] = {}
        r2: dict[int, float] = {}
        parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for t, j in enumerate(self._candidates(A) if d > 1 else []):
            sv = np.sort(A[~np.isnan(A[:, j]), j])
            z = _rank_gauss(sv, A[:, j])
            ok = ~np.isnan(z)
            others = np.delete(A, j, axis=1)
            pred = np.full(n, np.nan)
            fold_models = []
            for f in range(self.n_folds):
                fit_rows = ok & (folds != f)
                m = self._column_model(1000 * t + f).fit(others[fit_rows], z[fit_rows])
                fold_models.append(m)
                rows = folds == f
                pred[rows] = m.predict(others[rows])
            var = float(np.nanvar(z[ok]))
            score = 1.0 - float(np.nanmean((z[ok] - pred[ok]) ** 2)) / var if var > 0 else 0.0
            if not (self.min_r2 <= score <= self.max_r2):
                continue
            targets.append(j)
            sorted_vals[j] = sv
            models[j] = fold_models
            r2[j] = score
            parts[j] = (pred, z - pred)
        self.targets_ = targets
        self.r2_ = r2
        self._sorted = sorted_vals
        self._models = models
        F = self._assemble(parts, n)
        return F[:n_lab], (None if X_unlabeled is None else F[n_lab:])

    def fit(self, X: object, X_unlabeled: object | None = None) -> "ColumnResidualStage":
        self.fit_transform(X, X_unlabeled)
        return self

    def transform(self, X: object) -> np.ndarray:
        """Features for new rows, averaging the fold models (inductive use)."""
        if not hasattr(self, "targets_"):
            raise RuntimeError("stage is not fitted")
        X = _as_float_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of columns than at fit")
        parts = {}
        for j in self.targets_:
            z = _rank_gauss(self._sorted[j], X[:, j])
            others = np.delete(X, j, axis=1)
            pred = np.mean([m.predict(others) for m in self._models[j]], axis=0)
            parts[j] = (pred, z - pred)
        return self._assemble(parts, X.shape[0])

    def feature_names(self, input_names: list[str] | None = None) -> list[str]:
        names = input_names or [f"x{j}" for j in range(self.n_features_in_)]
        out = []
        if "pred" in self.emit:
            out += [f"us_pred_{names[j]}" for j in self.targets_]
        if "resid" in self.emit:
            out += [f"us_resid_{names[j]}" for j in self.targets_]
        if "surprise" in self.emit and self.targets_:
            out.append("us_surprise")
        return out

    def _assemble(self, parts: dict, n: int) -> np.ndarray:
        cols = []
        if "pred" in self.emit:
            cols += [parts[j][0] for j in self.targets_]
        if "resid" in self.emit:
            cols += [parts[j][1] for j in self.targets_]
        if "surprise" in self.emit and self.targets_:
            R = np.column_stack([parts[j][1] for j in self.targets_])
            with np.errstate(all="ignore"):
                cols.append(np.nanmean(R**2, axis=1))
        if not cols:
            return np.empty((n, 0))
        return np.column_stack(cols)


def _is_classifier(est: object) -> bool:
    return getattr(est, "_estimator_type", None) == "classifier" or hasattr(est, "predict_proba")


class UnsupervisedStageModel:
    """Opt-in wrapper: unsupervised stage first, supervised booster second.

    Parameters
    ----------
    estimator : estimator object
        An unfitted AlloyGBM estimator (``GBMRegressor`` or ``GBMClassifier``)
        or any scikit-learn style estimator. It is cloned for each fit via
        ``get_params``/``set_params`` when available.
    stage : str or stage object
        ``"column_residuals"`` (default) builds a :class:`ColumnResidualStage`
        with ``stage_params``; or pass an object following the stage protocol.
    stage_params : dict, optional
    gate : bool
        Also fit on the raw columns and keep the version with the lower
        validation loss (log loss for classifiers, RMSE for regressors).
    gate_fraction : float
        Validation fraction held out for the gate when ``fit`` gets no
        ``eval_set``. The chosen version is then refit on all rows.
    seed : int

    Fitted attributes
    -----------------
    stage_, estimator_, gate_choice_ ("stage" or "raw"), gate_losses_.

    Notes
    -----
    Labels never reach the stage. Rows passed as ``X_unlabeled`` (and the
    ``eval_set`` rows) are fed to the stage without labels; their out-of-fold
    features are kept so :meth:`predict_unlabeled` can score them
    transductively. :meth:`predict` on new rows uses the averaged fold models.
    """

    def __init__(
        self,
        estimator: object,
        stage: object = "column_residuals",
        stage_params: dict | None = None,
        gate: bool = True,
        gate_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        if not (0.0 < float(gate_fraction) < 0.5):
            raise ValueError("gate_fraction must be in (0, 0.5)")
        self.estimator = estimator
        self.stage = stage
        self.stage_params = stage_params
        self.gate = bool(gate)
        self.gate_fraction = float(gate_fraction)
        self.seed = int(seed)

    # -- helpers -----------------------------------------------------------
    def _new_estimator(self) -> Any:
        est = self.estimator
        if hasattr(est, "get_params") and hasattr(est, "set_params"):
            return type(est)(**est.get_params())
        import copy

        return copy.deepcopy(est)

    def _new_stage(self) -> Any:
        if isinstance(self.stage, str):
            if self.stage != "column_residuals":
                raise ValueError(f"unknown stage {self.stage!r}")
            params = {"seed": self.seed}
            params.update(self.stage_params or {})
            return ColumnResidualStage(**params)
        if self.stage_params:
            raise ValueError("stage_params only applies to a named stage")
        import copy

        return copy.deepcopy(self.stage)

    def _numeric(self, X: object) -> np.ndarray:
        if hasattr(X, "iloc"):
            return np.asarray(X[self._num_cols], dtype=np.float64)
        return _as_float_matrix(X)

    def _augment(self, X: object, F: np.ndarray) -> object:
        if hasattr(X, "iloc"):
            import pandas as pd

            extra = pd.DataFrame(F, columns=self._stage_names, index=X.index)
            return pd.concat([X, extra], axis=1)
        return np.hstack([_as_float_matrix(X), F])

    def _loss(self, model: Any, X: object, y: np.ndarray) -> float:
        if self._classifier:
            proba = np.clip(np.asarray(model.predict_proba(X), dtype=np.float64), 1e-15, 1.0)
            proba /= proba.sum(axis=1, keepdims=True)
            classes = list(model.classes_)
            idx = np.searchsorted(classes, y) if classes == sorted(classes) else np.array(
                [classes.index(v) for v in y]
            )
            return float(-np.mean(np.log(proba[np.arange(len(y)), idx])))
        pred = np.asarray(model.predict(X), dtype=np.float64)
        return float(np.sqrt(np.mean((pred - y) ** 2)))

    def _fit_est(self, X: object, y: np.ndarray, eval_set: tuple | None, fit_kwargs: dict) -> Any:
        est = self._new_estimator()
        if eval_set is not None:
            return est.fit(X, y, eval_set=eval_set, **fit_kwargs)
        return est.fit(X, y, **fit_kwargs)

    def _rows(self, X: object, idx: np.ndarray) -> object:
        return X.iloc[idx] if hasattr(X, "iloc") else _as_float_matrix(X)[idx]

    # -- public API ----------------------------------------------------------
    def fit(
        self,
        X: object,
        y: object,
        *,
        X_unlabeled: object | None = None,
        eval_set: tuple[object, object] | None = None,
        **fit_kwargs: object,
    ) -> "UnsupervisedStageModel":
        """Fit the stage on unlabeled structure, then the booster on labels.

        Extra keyword arguments go to the wrapped estimator's ``fit``. Row-wise
        keyword arguments (for example ``sample_weight``) are only supported
        with ``gate=False`` or an explicit ``eval_set``, because the internal
        gate split cannot slice arbitrary keyword arguments.
        """
        y = np.asarray(y)
        self._classifier = _is_classifier(self.estimator)
        if hasattr(X, "iloc"):
            self._num_cols = [c for c in X.columns if np.issubdtype(np.asarray(X[c]).dtype, np.number)]
            input_names = [str(c) for c in self._num_cols]
        else:
            self._num_cols = None
            input_names = None
        Xn = self._numeric(X)
        blocks = [Xn]
        n_eval = 0
        if eval_set is not None:
            Xe_num = self._numeric(eval_set[0])
            blocks.append(Xe_num)
            n_eval = Xe_num.shape[0]
        n_unl = 0
        if X_unlabeled is not None:
            Xu_num = self._numeric(X_unlabeled)
            blocks.append(Xu_num)
            n_unl = Xu_num.shape[0]
        extra = np.vstack(blocks[1:]) if len(blocks) > 1 else None
        stage = self._new_stage()
        F, F_extra = stage.fit_transform(Xn, extra)
        self.stage_ = stage
        if hasattr(stage, "feature_names"):
            self._stage_names = stage.feature_names(input_names)
        else:
            self._stage_names = [f"us_{i}" for i in range(F.shape[1])]
        F_eval = F_extra[:n_eval] if n_eval else None
        self.unlabeled_features_ = F_extra[n_eval : n_eval + n_unl] if n_unl else None
        self._X_unlabeled = X_unlabeled if n_unl else None

        X_aug = self._augment(X, F)
        self.gate_losses_: dict[str, float] = {}
        if F.shape[1] == 0:
            self.gate_choice_ = "raw"
            ev = eval_set
            self.estimator_ = self._fit_est(X, y, ev, fit_kwargs)
            return self
        if not self.gate:
            ev = None if eval_set is None else (self._augment(eval_set[0], F_eval), eval_set[1])
            self.gate_choice_ = "stage"
            self.estimator_ = self._fit_est(X_aug, y, ev, fit_kwargs)
            return self

        if eval_set is not None:
            Xe, ye = eval_set[0], np.asarray(eval_set[1])
            m_raw = self._fit_est(X, y, (Xe, ye), fit_kwargs)
            Xe_aug = self._augment(Xe, F_eval)
            m_stage = self._fit_est(X_aug, y, (Xe_aug, ye), fit_kwargs)
            self.gate_losses_ = {"raw": self._loss(m_raw, Xe, ye), "stage": self._loss(m_stage, Xe_aug, ye)}
            use_stage = self.gate_losses_["stage"] < self.gate_losses_["raw"]
            self.gate_choice_ = "stage" if use_stage else "raw"
            self.estimator_ = m_stage if use_stage else m_raw
            return self

        rng = np.random.default_rng(self.seed + 17)
        n = y.shape[0]
        if self._classifier:
            hold = np.zeros(n, dtype=bool)
            for c in np.unique(y):
                idx = np.flatnonzero(y == c)
                k = int(round(self.gate_fraction * idx.size))
                if idx.size >= 2:
                    hold[rng.choice(idx, size=max(1, min(k, idx.size - 1)), replace=False)] = True
        else:
            hold = np.zeros(n, dtype=bool)
            hold[rng.choice(n, size=max(1, int(round(self.gate_fraction * n))), replace=False)] = True
        tr, va = np.flatnonzero(~hold), np.flatnonzero(hold)
        m_raw = self._fit_est(self._rows(X, tr), y[tr], (self._rows(X, va), y[va]), fit_kwargs)
        m_stage = self._fit_est(
            self._rows(X_aug, tr), y[tr], (self._rows(X_aug, va), y[va]), fit_kwargs
        )
        self.gate_losses_ = {
            "raw": self._loss(m_raw, self._rows(X, va), y[va]),
            "stage": self._loss(m_stage, self._rows(X_aug, va), y[va]),
        }
        use_stage = self.gate_losses_["stage"] < self.gate_losses_["raw"]
        self.gate_choice_ = "stage" if use_stage else "raw"
        self.estimator_ = self._fit_est(X_aug if use_stage else X, y, None, fit_kwargs)
        return self

    def _prepare(self, X: object) -> object:
        if self.gate_choice_ == "raw":
            return X
        return self._augment(X, self.stage_.transform(self._numeric(X)))

    def _prepare_unlabeled(self) -> object:
        if self._X_unlabeled is None:
            raise RuntimeError("fit was not given X_unlabeled")
        if self.gate_choice_ == "raw":
            return self._X_unlabeled
        return self._augment(self._X_unlabeled, self.unlabeled_features_)

    def predict(self, X: object) -> np.ndarray:
        return self.estimator_.predict(self._prepare(X))

    def predict_proba(self, X: object) -> np.ndarray:
        return self.estimator_.predict_proba(self._prepare(X))

    def predict_unlabeled(self) -> np.ndarray:
        """Predictions for the ``X_unlabeled`` rows given at fit, using their
        out-of-fold stage features (transductive use)."""
        return self.estimator_.predict(self._prepare_unlabeled())

    def predict_proba_unlabeled(self) -> np.ndarray:
        return self.estimator_.predict_proba(self._prepare_unlabeled())

    @property
    def classes_(self) -> np.ndarray:
        return self.estimator_.classes_
