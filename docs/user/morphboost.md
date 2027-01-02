# MorphBoost (Adaptive Split Criterion)

MorphBoost is an opt-in training mode in AlloyGBM that augments the standard
gradient-gain split criterion with a normalized information-theoretic term,
plus several round-aware leaf adjustments. Enabling it adds an optional
section to the saved model; the format stays compatible.

The implementation follows the formulation in
[Kriuk (2025), *MorphBoost*](https://arxiv.org/pdf/2511.13234), with a few
deliberate corrections vs. the paper's reference code (the warmup blend
actually engages, leaf magnitudes are clamped consistently, etc.).

## When To Use It

MorphBoost tends to help most on:

- Tabular problems with low signal-to-noise ratio (financial residuals,
  Numerai-style returns, etc.) where the standard gain criterion can
  overfit to spurious local-best splits
- Workloads where you want the model to find structure that a
  pure-gradient-gain learner misses early in training
- Production setups where you want the optimizer to be relatively robust
  to hyperparameter choice — MorphBoost's defaults are reasonable across
  a wide range of `n_estimators` and `max_depth`

It is not necessarily faster or more accurate on every dataset; on clean
tabular data the standard mode usually matches or beats it. Treat MorphBoost
as a configuration to compare against the default on your own validation
data rather than a strict upgrade.

## How It Works (At A Glance)

For every candidate split, the gain is

```
raw_gradient_gain = standard XGBoost-style gradient gain
gradient_score     = raw_gradient_gain / ((parent_hessian + lambda_l2) * ema_grad_std**2)
info_score         = normalized information-gain term over the partition
morph_weight       = tanh(3 * iteration / n_estimators)  # horizon-scaled ramp
info_weight        = info_score_weight * morph_weight

gain = (1 - info_weight) * gradient_score
     +  info_weight * info_score
     +  optional post-warmup balance penalty
```

In addition:

- A per-class EMA over gradient statistics tracks recent training dynamics
  and shapes split selection during evaluation.
- Leaf values are scaled by a depth-based penalty
  (`depth_penalty_base ** (depth / 3)`) and a per-iteration shrinkage
  (`1 - morph_rate * progress`) so deeper / later trees contribute less.
- An optional balance penalty discourages highly imbalanced splits
  (e.g. 99/1 partitions).

## Split Search Implementation

Numeric MorphBoost split search is exhaustive: every valid threshold and both
missing-value directions are evaluated. Ordinary post-warmup scans use safe
eight-lane SIMD, while pure-gradient warmup rounds dispatch to the exact
standard scanner. MorphBoost combined with DRO leaves or factor split
penalties remains on the scalar scanner, as do native categorical splits.
These fallbacks change performance, not the gain contract.

See the [PR #132 benchmark report](https://github.com/LGA-Personal/AlloyGBM/blob/main/docs/benchmarks/morphboost_pr132.md)
for scanner and end-to-end measurements.

A learning-rate schedule can also be activated independently of MorphBoost
(see `lr_schedule` below).

## Enabling It

Pass `training_mode="morph"` to `GBMRegressor`, `GBMClassifier`,
`GBMRanker` or `MultiLabelGBMRanker` (both modes).

```python
from alloygbm import GBMRegressor

model = GBMRegressor(
    n_estimators=1200,
    max_depth=6,
    learning_rate=0.05,
    training_mode="morph",
    seed=7,
)
model.fit(X_train, y_train)
```

`training_mode` accepts `"auto"` (default), `"manual"`, or `"morph"`. The
first two both use the standard split criterion.

Two defaults change under MorphBoost: `n_estimators="auto"` falls back to a
fixed 100 rounds at learning rate 0.1 (the leaf shrinkage schedule depends on
the round count, so it cannot be chosen by a holdout), and `max_depth="auto"`
is 6. Pass an explicit `n_estimators`, and an `eval_set` with
`early_stopping_rounds` if you want early stopping. Vector-leaf multiclass and
quantized gradients are not available with MorphBoost.

## Parameters

All MorphBoost-related parameters are exposed as top-level keyword arguments
on the estimator; the table below notes any mode-specific behavior.

| Parameter | Default | Description |
|---|---|---|
| `morph_rate` | `0.1` | Per-iteration leaf shrinkage rate. Larger values shrink late-round leaves more aggressively. Range `[0.0, 1.0]`. |
| `evolution_pressure` | `0.2` | Strength of EMA-driven gain shaping. Range `[0.0, 1.0]`. |
| `morph_warmup_iters` | `5` | Number of initial rounds for which the morph blend collapses to the pure gradient gain. Helps stabilize early training. |
| `info_score_weight` | `0.1` | Maximum mixing weight for the information-theoretic term. Its effective value ramps from zero after warmup to this value over the fit horizon. Range `[0.0, 1.0]`. Setting to `0.0` disables the info term entirely (gradient-gain only). |
| `depth_penalty_base` | `0.9` | Base of the depth penalty applied to leaf magnitudes (`depth_penalty_base ** (child_depth / 3.0)`). Range `(0.0, 1.0]`. `1.0` disables the penalty. |
| `balance_penalty` | `True` | Whether to apply a small penalty to highly imbalanced splits. |
| `lr_schedule` | `"constant"` | Per-iteration LR schedule. One of `"constant"` or `"warmup_cosine"`. Independent of MorphBoost — usable on its own. |
| `lr_warmup_frac` | `0.1` | Fraction of `n_estimators` to spend in the linear-warmup phase when `lr_schedule="warmup_cosine"`. Range `[0.0, 1.0]`. Must be left at the default `0.1` when `lr_schedule="constant"`; non-default values with a constant schedule raise `ValueError`. |

## Learning-Rate Schedules

`lr_schedule` is a separate, independent feature. It applies regardless of
`training_mode`. Two schedules are currently supported:

- `"constant"` (default) — single fixed `learning_rate` for all rounds.
- `"warmup_cosine"` — linear warmup from a small fraction of `learning_rate`
  up to `learning_rate` over the first `lr_warmup_frac * n_estimators`
  rounds, then half-cosine decay to a floor of `0.01 * learning_rate` over
  the remainder.

The warmup-cosine schedule is most useful at very low `learning_rate` and
high `n_estimators` (e.g. `n_estimators=5000`, `learning_rate=0.01`). At
ordinary settings (e.g. `n_estimators=300`, `learning_rate=0.05`), the
constant schedule is usually fine.

```python
model = GBMRegressor(
    n_estimators=5000,
    learning_rate=0.01,
    training_mode="morph",
    lr_schedule="warmup_cosine",
    lr_warmup_frac=0.1,
)
```

When a non-constant LR schedule is active, AlloyGBM's auto-stopping logic
becomes schedule-aware:

- Empty or slightly-negative-improvement rounds during the explicit warmup
  phase do not terminate training; they are skipped.
- After warmup, use validation early stopping when you want a convergence
  stop; training-loss stopping is disabled by default.

This means the schedule is safe to use even with `n_estimators=5000` —
training won't terminate after a handful of warmup rounds.

## Tuning Notes

MorphBoost fits can differ from AlloyGBM 1.2.0 because the balance penalty
now grows as splits become more imbalanced and the gradient EMA starts from
the first valid round. Setting `balance_penalty=False` disables the penalty
but still uses the new EMA initialization. Compare ablations against the
same dataset, split, and seed on 1.2.0 when measuring the combined effect.

- Start from the defaults. They are not aggressive.
- If you suspect the info term is dominating, lower `info_score_weight`
  below its default of `0.1`, or set it to `0.0` to keep only the gradient
  gain. Its influence is comparable across node sizes and target scales, so a
  setting transfers between runs.
- If your trees are growing too aggressively at depth, lower
  `depth_penalty_base` from `0.9` to `0.85`.
- The blend is horizon-scaled: it reaches its main transition around one third
  of the requested rounds and approaches its configured maximum near the end.
  Increase `morph_warmup_iters` only when you explicitly want more pure-gradient
  initial rounds.
- For long, low-LR runs (`n_estimators >= 1500`, `learning_rate <= 0.02`),
  try `lr_schedule="warmup_cosine"` — empirically improves stability.

## Combining With Piecewise-Linear Leaves

`training_mode="morph"` composes with `leaf_model="linear"`. The MorphBoost
gain criterion is used for split selection, and each resulting leaf still
fits a closed-form linear model via the ridge solve. Pair with
`lambda_l2 >= 0.01` for weight stability. See
[Specialized training modes](special-modes.md#linear-leaves).

## Combining With DRO Leaves

`training_mode="morph"` also composes with `leaf_solver="dro"` when
`leaf_model="constant"`. The robust gradient gain and scalar leaf value are
computed first; MorphBoost then blends the robust gradient gain with its
information score and applies the usual depth/iteration leaf scaling.

## Persistence

Models trained with `training_mode="morph"` save and load like any other
model. The MorphBoost configuration and gradient statistics are stored in an
optional artifact section, so continued training (`warm_start` or
`init_model`) resumes the statistics. A continued fit is not identical to one
longer fit, because the leaf shrinkage depends on each fit's round count.
