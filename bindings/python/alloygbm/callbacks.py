"""Per-round training callbacks.

Pass ``callbacks=[...]`` to ``fit`` on :class:`~alloygbm.GBMRegressor`,
:class:`~alloygbm.GBMClassifier` or :class:`~alloygbm.GBMRanker`. Each
callback is called after every boosting round with a :class:`CallbackEnv`:

.. code-block:: python

    def log_round(env):
        print(env.round, env.training_loss, env.validation_loss)

    model.fit(X, y, eval_set=(X_val, y_val), callbacks=[log_round])

A callback that returns a truthy value stops training after that round (with
``early_stopping_rounds`` set, the model keeps its best validation round, as
for any early stop). A callback that raises aborts ``fit`` and the exception
propagates unchanged, which is how
:class:`alloygbm.integration.optuna.AlloyPruningCallback` prunes trials.

Callbacks only observe training: a fit whose callbacks never stop it trains
exactly the same model as a fit without callbacks.

With ``n_estimators="auto"`` and no ``eval_set``, one ``fit`` runs two
training passes: a holdout pass that picks the round count, then a refit on
every row (see :attr:`CallbackEnv.phase`). A stop during the holdout pass ends
that pass only; the refit then trains the round count picked from it, and the
callbacks are called again for the refit, with ``round`` restarting at 1.

Callbacks run while the native trainer holds a worker thread, not on the
thread that called ``fit``. Thread-local state and ``contextvars`` set by the
caller are not visible inside a callback, and thread-bound objects (such as a
``sqlite3`` connection opened with ``check_same_thread=True``) can't be used
from one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CallbackEnv",
    "PHASE_AUTO_ROUNDS_HOLDOUT",
    "PHASE_AUTO_ROUNDS_REFIT",
    "PHASE_FIT",
    "record_evaluation",
]

#: An ordinary fit (explicit ``n_estimators``, or ``"auto"`` with ``eval_set``).
PHASE_FIT = "fit"
#: The internal-holdout pass that picks ``n_estimators="auto"``'s round count.
#: It has a validation loss even when no ``eval_set`` was given.
PHASE_AUTO_ROUNDS_HOLDOUT = "auto_rounds_holdout"
#: The refit on every row that follows the holdout pass (no validation loss).
PHASE_AUTO_ROUNDS_REFIT = "auto_rounds_refit"


@dataclass(frozen=True)
class CallbackEnv:
    """What a callback sees after each boosting round.

    Attributes
    ----------
    model : estimator
        The estimator being fitted. Its fitted attributes are not final yet.
    round : int
        Rounds completed so far in the current training pass (1-based).
    training_loss : float
        The objective's training loss after this round.
    validation_loss : float or None
        The objective's validation loss after this round, when the pass has
        validation data (``eval_set``, or the automatic-rounds holdout).
    custom_metric : float or None
        The ``eval_metric`` value on the validation data after this round,
        when ``eval_metric`` is set (single-output models only).
    phase : str
        :data:`PHASE_FIT`, :data:`PHASE_AUTO_ROUNDS_HOLDOUT` or
        :data:`PHASE_AUTO_ROUNDS_REFIT`. With ``n_estimators="auto"`` and no
        ``eval_set``, one ``fit`` runs a holdout pass and then a refit, and
        ``round`` restarts at 1 for the refit.
    """

    model: Any
    round: int
    training_loss: float
    validation_loss: float | None
    custom_metric: float | None
    phase: str


Callback = Callable[[CallbackEnv], Any]


def validate_callbacks(callbacks: object) -> tuple[Callback, ...] | None:
    """Normalize the ``callbacks`` fit argument to a tuple (or None)."""
    if callbacks is None:
        return None
    if callable(callbacks):
        callbacks = [callbacks]
    if isinstance(callbacks, (str, bytes)) or not isinstance(callbacks, Iterable):
        raise TypeError("callbacks must be a callable or a list of callables")
    normalized = tuple(callbacks)
    for callback in normalized:
        if not callable(callback):
            raise TypeError(
                f"callbacks must be callables taking a CallbackEnv, got {callback!r}"
            )
    return normalized or None


class _Dispatcher:
    """Fans one native round report out to every user callback."""

    def __init__(self, model: Any, callbacks: tuple[Callback, ...]) -> None:
        self.model = model
        self.callbacks = callbacks
        self.phase = PHASE_FIT
        self.raised: BaseException | None = None

    def __call__(
        self,
        round_: int,
        training_loss: float,
        validation_loss: float | None,
        custom_metric: float | None,
    ) -> bool:
        env = CallbackEnv(
            model=self.model,
            round=int(round_),
            training_loss=float(training_loss),
            validation_loss=None if validation_loss is None else float(validation_loss),
            custom_metric=None if custom_metric is None else float(custom_metric),
            phase=self.phase,
        )
        stop = False
        for callback in self.callbacks:
            try:
                # Truthiness is evaluated inside the guard too: a return value
                # whose bool() raises (e.g. a NumPy array) is the callback's
                # error, not a native-path failure to retry.
                stop = bool(callback(env)) or stop
            except BaseException as exc:
                self.raised = exc
                raise
        return stop


_active: ContextVar[_Dispatcher | None] = ContextVar("alloygbm_fit_callbacks", default=None)


@contextmanager
def fit_callbacks(model: Any, callbacks: tuple[Callback, ...] | None):
    """Make ``callbacks`` the active ones for the native fits inside.

    Always sets the context, so a fit nested inside another one (e.g. an
    estimator fitted inside a callback-enabled fit) does not inherit the
    outer fit's callbacks.
    """
    dispatcher = _Dispatcher(model, callbacks) if callbacks else None
    token = _active.set(dispatcher)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def callback_phase(phase: str):
    """Label the native fits inside with ``phase`` (see :class:`CallbackEnv`)."""
    dispatcher = _active.get()
    if dispatcher is None:
        yield
        return
    previous = dispatcher.phase
    dispatcher.phase = phase
    try:
        yield
    finally:
        dispatcher.phase = previous


def native_callback_kwargs() -> dict[str, object]:
    """Keyword arguments that hand the active callbacks to a native fit."""
    dispatcher = _active.get()
    return {} if dispatcher is None else {"round_callback": dispatcher}


def callback_raised() -> bool:
    """Whether a user callback raised during the current fit."""
    dispatcher = _active.get()
    return dispatcher is not None and dispatcher.raised is not None


def record_evaluation(history: dict[str, list[Any]]) -> Callback:
    """Return a callback that appends each round's values to ``history``.

    ``history`` gets ``"phase"``, ``"round"`` and ``"training_loss"`` for every
    round, and ``"validation_loss"`` / ``"custom_metric"`` for rounds that have
    them. Entries from every training pass of the fit are appended in order, so
    in a two-pass automatic-rounds fit ``"validation_loss"`` is shorter than
    ``"round"`` (the refit has no validation data); use ``history["phase"]``
    to tell the passes apart.
    """
    if not isinstance(history, dict):
        raise TypeError("history must be a dict")
    history.clear()

    def _record(env: CallbackEnv) -> None:
        history.setdefault("phase", []).append(env.phase)
        history.setdefault("round", []).append(env.round)
        history.setdefault("training_loss", []).append(env.training_loss)
        if env.validation_loss is not None:
            history.setdefault("validation_loss", []).append(env.validation_loss)
        if env.custom_metric is not None:
            history.setdefault("custom_metric", []).append(env.custom_metric)

    return _record
