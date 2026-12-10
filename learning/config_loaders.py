from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from learning.flow.flow_config import FlowConfig
from learning.manifolds.geodesic_interpolator import GEODESIC_INTERPOLATION_NAMES
from learning.manifolds.trajectory_metric import METRIC_NAMES
from learning.policy_variant import POLICY_TYPE_NAMES
from learning.flow.unet_config import UnetConfig
from planning.config import load_yaml_config

DEFAULT_DAGGER_TRAINING_CONFIG: dict[str, object] = {
    "dagger_iterations": 4,
    "trajectories_per_iteration": [20],
    "steps_per_trajectory": 150,
    "action_noise_std": 0.0,
    "expert_beta_per_iteration": [0.8],
    "target_epochs_per_round": [30.0],
    "eval_episodes": 10,
    "eval_steps": None,
    "eval_seed_start": 10000,
    "eval_action_noise_std": 0.0,
    "batch_size": 1024,
    "learning_rate": 1e-4,
    "seed": 99,
    "max_train_steps": None,
    "training_curriculum": None,
    "round_seeds": None,
    "restart_round_seed": False,
    "initial_states": None,
    "goal_states": None,
    "tolerance_overrides": None,
    "eval_tolerance_overrides": None,
    "num_workers": 1,
}

DEFAULT_PREDICTION_HORIZON = 16


@lru_cache(maxsize=None)
def _cached_yaml_config(policy_config_path: Path) -> dict[str, object]:
    """Avoid re-parsing the same policy YAML once per load_* call in a training run."""
    return load_yaml_config(policy_config_path)


def _mapping_section(parent: Mapping[str, object], key: str, label: str) -> Mapping[str, object]:
    section = parent.get(key, {})
    if not isinstance(section, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    return section


def _model_section(policy_config_path: Path) -> tuple[dict[str, object], Mapping[str, object]]:
    raw_config = _cached_yaml_config(policy_config_path)
    model_section = raw_config.get("model", raw_config)
    if not isinstance(model_section, Mapping):
        raise ValueError("Model config 'model' section must be a mapping.")
    return raw_config, model_section


def load_dagger_training_config(policy_config_path: Path | None) -> dict[str, object]:
    """Load optional DAgger CLI defaults from a policy configuration file."""
    config = dict(DEFAULT_DAGGER_TRAINING_CONFIG)
    if policy_config_path is None:
        return config

    raw_config, model_section = _model_section(policy_config_path)
    training_section = raw_config.get("training", model_section.get("training", {}))
    if not isinstance(training_section, Mapping):
        raise ValueError("Policy config 'training' section must be a mapping.")
    unknown_keys = sorted(set(training_section) - set(DEFAULT_DAGGER_TRAINING_CONFIG))
    if unknown_keys:
        raise ValueError(
            f"Unknown key(s) in policy config 'training' section: {unknown_keys}. "
            f"Supported keys are: {sorted(DEFAULT_DAGGER_TRAINING_CONFIG)}."
        )
    config.update(training_section)
    return config


def load_unet_config(policy_config_path: Path) -> UnetConfig:
    """The ``model.unet`` section (``dim``, ``dim_mults``); what it omits keeps the SafeFlowMPC defaults."""
    _, model_section = _model_section(policy_config_path)
    unet_section = _mapping_section(model_section, "unet", "Model config 'model.unet'")
    dim_mults = unet_section.get("dim_mults", UnetConfig.dim_mults)
    if not isinstance(dim_mults, (list, tuple)) or not dim_mults:
        raise ValueError("'model.unet.dim_mults' must be a non-empty list of integers.")
    return UnetConfig(dim=int(unet_section.get("dim", UnetConfig.dim)), dim_mults=tuple(int(m) for m in dim_mults))


def load_prediction_horizon(policy_config_path: Path | None) -> int:
    """The ``model.prediction_horizon``: how many actions the policy predicts per state (the length of the chunk of positions DAgger
    labels with the expert's plan); ``DEFAULT_PREDICTION_HORIZON`` if the config omits it."""
    if policy_config_path is None:
        return DEFAULT_PREDICTION_HORIZON
    _, model_section = _model_section(policy_config_path)
    horizon = model_section.get("prediction_horizon", DEFAULT_PREDICTION_HORIZON)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("'model.prediction_horizon' must be a positive integer.")
    return horizon


def load_execution_horizon(policy_config_path: Path | None, prediction_horizon: int) -> int:
    """The ``model.execution_horizon``: how many control periods the first jerks of the policy's chunk are executed for
    before it is asked again (1 if the config omits it); at most the ``prediction_horizon``."""
    if policy_config_path is None:
        return 1
    _, model_section = _model_section(policy_config_path)
    horizon = model_section.get("execution_horizon", 1)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= prediction_horizon:
        raise ValueError(f"'model.execution_horizon' must be an integer from 1 to the prediction horizon ({prediction_horizon}).")
    return horizon


def load_policy_type(policy_config_path: Path | None) -> str:
    if policy_config_path is None:
        return "flow"
    _, model_section = _model_section(policy_config_path)
    policy_type_raw = model_section.get("policy_type", "flow")
    if not isinstance(policy_type_raw, str) or policy_type_raw.strip().lower() not in POLICY_TYPE_NAMES:
        raise ValueError(f"'model.policy_type' must be one of {set(POLICY_TYPE_NAMES)}.")
    return policy_type_raw.strip().lower()


def load_flow_config(policy_config_path: Path | None) -> FlowConfig:
    if policy_config_path is None:
        return FlowConfig()

    _, model_section = _model_section(policy_config_path)
    flow_section = _mapping_section(model_section, "flow", "Model config 'model.flow'")

    history_length = flow_section.get("history_length", FlowConfig.history_length)
    if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 1:
        raise ValueError("'model.flow.history_length' must be a positive integer.")

    metric_raw = flow_section.get("trajectory_metric", FlowConfig.trajectory_metric)
    if not isinstance(metric_raw, str) or metric_raw.strip().lower() not in METRIC_NAMES:
        raise ValueError(f"'model.flow.trajectory_metric' must be one of {METRIC_NAMES}, got {metric_raw!r}.")
    trajectory_metric = metric_raw.strip().lower()

    alpha_raw = flow_section.get("sobolev_alpha", FlowConfig.sobolev_alpha)
    if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)) or not math.isfinite(alpha_raw) or alpha_raw <= 0:
        raise ValueError(f"'model.flow.sobolev_alpha' must be a positive finite number, got {alpha_raw!r}.")

    interp_raw = flow_section.get("geodesic_interpolation", FlowConfig.geodesic_interpolation)
    if not isinstance(interp_raw, str) or interp_raw.strip().lower() not in GEODESIC_INTERPOLATION_NAMES:
        raise ValueError(
            f"'model.flow.geodesic_interpolation' must be one of {GEODESIC_INTERPOLATION_NAMES}, got {interp_raw!r}."
        )
    geodesic_interpolation = interp_raw.strip().lower()

    use_guidance = flow_section.get("use_guidance", FlowConfig.use_guidance)
    if not isinstance(use_guidance, bool):
        raise ValueError(f"'model.flow.use_guidance' must be a boolean, got {use_guidance!r}.")

    use_conflict_resolver = flow_section.get("use_conflict_resolver", FlowConfig.use_conflict_resolver)
    if not isinstance(use_conflict_resolver, bool):
        raise ValueError(f"'model.flow.use_conflict_resolver' must be a boolean, got {use_conflict_resolver!r}.")

    return FlowConfig(
        num_inference_steps=int(flow_section.get("num_inference_steps", 10)),
        history_length=history_length,
        trajectory_metric=trajectory_metric,
        sobolev_alpha=float(alpha_raw),
        geodesic_interpolation=geodesic_interpolation,
        use_guidance=use_guidance,
        use_conflict_resolver=use_conflict_resolver,
    )


def default_checkpoint_dir() -> Path:
    return Path("outputs/train_dagger")


def default_repo_id(timestamp: int) -> str:
    return f"local/franka_dagger_{timestamp}"


def default_dataset_root(timestamp: int) -> Path:
    return Path(f"data/lerobot_dataset_franka_dagger_{timestamp}")
