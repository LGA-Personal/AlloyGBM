"""Frozen author search spaces; never selected from outer test scores.

``sample_alloy_configs`` (v1) is the space of the recorded Lite runs and
stays byte-for-byte as it was. It samples every config under
``training_policy="manual"``, so the tuned arm loses what the auto policy
adds per task family (binary leaf L2 3 with a small Hessian floor and two
extra Newton steps per leaf, multiclass L2 3 with split-score noise, row
subsampling for both), and it only grows level-wise trees.

``sample_alloy_auto_configs`` (auto-v3) keeps the auto policy and samples
on top of it:

* a knob that is not sampled keeps the policy's choice (``lambda_l2=0.0``
  means "policy default"; ``random_strength`` and ``leaf_newton_steps``
  ``None`` likewise);
* half of the configs grow leaf-wise trees bounded by ``max_leaves``;
* categorical handling is searched (native splits for low-cardinality
  columns, target-encoding smoothing);
* extra Newton steps per binary leaf are searched, but only next to some
  leaf L2: without L2 they overshoot.

Each auto-v3 draw is a pure function of ``(seed, index)``, so the first
``k`` of ``n`` configs never change when ``n`` grows.
"""

from __future__ import annotations

from tabarena.models.alloygbm.model import AlloyGBMModel
from tabarena.utils.config_utils import CustomAGConfigGenerator


def sample_alloy_configs(n: int, seed: int = 1234) -> list[dict]:
    from ConfigSpace import Categorical, ConfigurationSpace, Float, Integer

    space = ConfigurationSpace(
        seed=seed,
        space=[
            Float("learning_rate", (0.01, 0.2), log=True),
            Integer("max_depth", (3, 10)),
            Integer("min_data_in_leaf", (1, 128), log=True),
            Float("row_subsample", (0.6, 1.0)),
            Float("col_subsample", (0.6, 1.0)),
            Categorical("lambda_l1", [0.0, 0.01, 0.1, 1.0, 10.0]),
            Categorical("lambda_l2", [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]),
            Categorical("continuous_binning_max_bins", [64, 128, 256]),
        ],
    )
    if n < 0:
        raise ValueError("configuration count must be nonnegative")
    configs = []
    for _ in range(n):
        sampled = dict(space.sample_configuration())
        sampled = {k: v.item() if hasattr(v, "item") else v for k, v in sampled.items()}
        sampled.update(
            training_policy="manual",
            training_mode="manual",
            n_estimators=10000,
            early_stopping_rounds=50,
            tree_growth="level",
            leaf_model="constant",
            boosting_mode="standard",
        )
        configs.append(sampled)
    return configs


gen_alloygbm = CustomAGConfigGenerator(
    model_cls=AlloyGBMModel, manual_configs=[{}], search_space_func=sample_alloy_configs
)


# Shared by every config: exhaustive early stopping on TabArena's supplied
# validation split, as in v1.
_FIXED = {
    "training_policy": "auto",
    "training_mode": "manual",
    "n_estimators": 10000,
    "early_stopping_rounds": 50,
    "leaf_model": "constant",
    "boosting_mode": "standard",
}

# Leaf L2 choices; 0.0 keeps the auto policy's value for the task family
# and is drawn twice as often as each explicit value.
_LAMBDA_L2 = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]
_LAMBDA_L2_WEIGHTS = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
_MIN_L2_FOR_NEWTON = 1.0


def _space(seed: int):
    from ConfigSpace import (
        Categorical,
        ConfigurationSpace,
        EqualsCondition,
        Float,
        Integer,
    )

    space = ConfigurationSpace(seed=seed)
    growth = Categorical("tree_growth", ["level", "leaf"])
    depth = Integer("max_depth", (3, 10))
    leaves = Integer("max_leaves", (8, 128), log=True)
    space.add(
        [
            Float("learning_rate", (0.02, 0.15), log=True),
            growth,
            depth,
            leaves,
            Integer("min_data_in_leaf", (1, 64), log=True),
            Categorical("lambda_l2", _LAMBDA_L2, weights=_LAMBDA_L2_WEIGHTS),
            Float("row_subsample", (0.6, 1.0)),
            Float("col_subsample", (0.5, 1.0)),
            Categorical("random_strength", ["policy", 0.0, 0.5, 1.0, 2.0]),
            Categorical("leaf_newton_steps", ["policy", 0, 1, 2, 4]),
            Categorical("max_cat_threshold", [0, 32, 128]),
            Float("categorical_smoothing", (2.0, 50.0), log=True),
            Categorical("continuous_binning_max_bins", [128, 256, 512]),
        ]
    )
    space.add(
        [
            EqualsCondition(depth, growth, "level"),
            EqualsCondition(leaves, growth, "leaf"),
        ]
    )
    return space


def _finish(sampled: dict) -> dict:
    config = {k: (v.item() if hasattr(v, "item") else v) for k, v in sampled.items()}
    for key in ("random_strength", "leaf_newton_steps"):
        if config.get(key) == "policy":
            config[key] = None
    if config["tree_growth"] == "leaf":
        # Leaf-wise trees are bounded by max_leaves; the depth cap only keeps
        # node ids in range.
        config["max_depth"] = 12
    l2 = float(config["lambda_l2"])
    if 0.0 < l2 < _MIN_L2_FOR_NEWTON:
        # Too little leaf L2 for extra Newton steps, including the policy's
        # default of two (an explicit lambda_l2 replaces the policy's L2 only).
        config["leaf_newton_steps"] = 0
    config.update(_FIXED)
    return config


def sample_alloy_auto_configs(n: int, seed: int = 1234) -> list[dict]:
    """Author space auto-v3; see the module docstring."""
    if n < 0:
        raise ValueError("configuration count must be nonnegative")
    configs = []
    for index in range(n):
        space = _space(seed * 1_000_003 + index)
        configs.append(_finish(dict(space.sample_configuration())))
    return configs


gen_alloygbm_auto = CustomAGConfigGenerator(
    model_cls=AlloyGBMModel,
    manual_configs=[{}],
    search_space_func=sample_alloy_auto_configs,
)
