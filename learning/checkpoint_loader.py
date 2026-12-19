"""Checkpoint loading and observation/action schema validation for trained DAgger policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from learning.config_loaders import load_execution_horizon, load_flow_config
from learning.data_utils import build_dataset_features
from learning.flow.flow_config import FlowConfig
from learning.flow.unet_config import UnetConfig
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from learning.policy_variant import POLICY_TYPE_NAMES
from systems.system_simulator import SystemSimulator


def resolve_checkpoint_observation_dimensions(
    checkpoint: Mapping[str, Any],
    simulator: SystemSimulator,
    requested_policy_type: str,
) -> tuple[int, int, int]:
    """Resolve and validate checkpoint dimensions against the evaluation simulator: (conditioning dimension, action
    dimension, history length)."""
    history_length = int(checkpoint["history_length"])
    features = build_dataset_features(simulator, int(checkpoint.get("prediction_horizon", 1)), history_length)

    # All flow-based policy variants share identical TemporalUnet weights and non-persistent buffers, so a checkpoint
    # trained under any of them can be evaluated as another.
    all_flow_types = set(POLICY_TYPE_NAMES)
    policy_type_equivalence = {name: all_flow_types for name in all_flow_types}
    checkpoint_policy_type = checkpoint.get("policy_type")
    if checkpoint_policy_type is not None:
        checkpoint_type_normalized = str(checkpoint_policy_type).lower()
        compatible_types = policy_type_equivalence.get(checkpoint_type_normalized, {checkpoint_type_normalized})
        if requested_policy_type not in compatible_types:
            raise ValueError(
                f"Checkpoint was trained as '{checkpoint_policy_type}', but evaluation requested "
                f"'{requested_policy_type}'."
            )

    environment_state_dim = int(features["observation.environment_state"]["shape"][0])
    history_dim = int(features["observation.history"]["shape"][0])
    expected_cond_dim = environment_state_dim + history_dim
    cond_dim = int(checkpoint.get("cond_dim", expected_cond_dim))
    if cond_dim != expected_cond_dim:
        raise ValueError(
            "Checkpoint observation schema is incompatible with the evaluation simulator: "
            f"checkpoint=(cond_dim={cond_dim}), "
            f"expected_cond_dim={expected_cond_dim}. "
            "Use a checkpoint trained with the same observation schema."
        )
    # The dataset's action is the flattened chunk (prediction_horizon rows), the policy's action_dim one row of positions
    expected_action_dim = int(simulator.n)
    action_dim = int(checkpoint.get("action_dim", expected_action_dim))
    if action_dim != expected_action_dim:
        raise ValueError(
            "Checkpoint action schema is incompatible with the evaluation simulator: "
            f"checkpoint=(action_dim={action_dim}), "
            f"expected_action_dim={expected_action_dim}. "
            "Use a checkpoint trained with the same action schema."
        )
    return cond_dim, action_dim, history_length


def _load_checkpoint_policy_components(
    model_dir: str,
    simulator: SystemSimulator,
    policy_type: str,
    device: torch.device,
) -> tuple[
    Mapping[str, Any],
    Mapping[str, torch.Tensor],
    int,
    int,
    int,
    UnetConfig,
    int,
]:
    """Load a metadata checkpoint and resolve its observation/action/network-size schema.

    Returns (checkpoint, state_dict, cond_dim, action_dim, history_length, unet,
    prediction_horizon).
    """
    checkpoint = torch.load(model_dir, map_location=device, weights_only=True)
    if not (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint):
        raise ValueError(
            f"'{policy_type}' models require a metadata checkpoint to infer the prediction_horizon "
            "and cannot be loaded from raw state dictionaries."
        )
    # Inference runs with the exponential moving average of the weights when the checkpoint has one
    state_dict = checkpoint.get("ema_model_state_dict", checkpoint["model_state_dict"])
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"'{policy_type}' checkpoint must contain a state dictionary.")

    prediction_horizon = int(checkpoint.get("prediction_horizon", 1))

    cond_dim, action_dim, history_length = resolve_checkpoint_observation_dimensions(
        checkpoint, simulator, policy_type
    )
    unet_raw = checkpoint.get("unet")
    if not isinstance(unet_raw, Mapping):
        raise ValueError(
            f"'{policy_type}' checkpoint has no 'unet' entry (the size of its temporal U-Net)."
        )
    unet = UnetConfig(dim=int(unet_raw["dim"]), dim_mults=tuple(int(m) for m in unet_raw["dim_mults"]))

    return (
        checkpoint,
        state_dict,
        cond_dim,
        action_dim,
        history_length,
        unet,
        prediction_horizon,
    )


def _resolve_policy_config_path(model_dir: str, policy_config: str | Path | None) -> Path | None:
    if policy_config is not None:
        return Path(policy_config)
    sibling_config = Path(model_dir).parent / "policy_config.yaml"
    return sibling_config if sibling_config.is_file() else None


def load_policy(
    policy_type: str,
    model_dir: str,
    simulator: SystemSimulator,
    planner_config: Mapping[str, Any],
    device: torch.device,
    policy_config: str | Path | None = None,
):
    """The policy of a DAgger checkpoint (the EMA weights when it has them), in eval mode on ``device``.

    ``planner_config`` is the validated expert config a ``safeflow`` policy builds its projector from.
    Inference-only settings (``execution_horizon`` and ``num_inference_steps``) are read from ``policy_config``
    or a sibling ``policy_config.yaml`` next to the checkpoint when present, falling back to the checkpoint metadata.
    """
    checkpoint, state_dict, cond_dim, action_dim, history_length, unet, prediction_horizon = (
        _load_checkpoint_policy_components(model_dir, simulator, policy_type, device)
    )
    flow_config = checkpoint["flow_config"]
    policy_config_path = _resolve_policy_config_path(model_dir, policy_config)
    default_flow = FlowConfig()
    if policy_config_path is not None:
        execution_horizon = load_execution_horizon(policy_config_path, prediction_horizon)
        num_inference_steps = load_flow_config(policy_config_path).num_inference_steps
    else:
        execution_horizon = int(checkpoint.get("execution_horizon", 1))  # absent: a run that executed one step per call
        num_inference_steps = int(flow_config["num_inference_steps"])
    spec = PolicySpec(
        policy_type=policy_type,
        position_dim=action_dim,
        cond_dim=cond_dim,
        history_length=history_length,
        execution_horizon=execution_horizon,
        prediction_horizon=prediction_horizon,
        position_scale=tuple(flow_config["position_scale"]),
        policy_params={
            "unet_dim": unet.dim,
            "unet_dim_mults": unet.dim_mults,
            "num_inference_steps": num_inference_steps,
            "trajectory_metric": str(flow_config.get("trajectory_metric", default_flow.trajectory_metric)),
            "sobolev_alpha": float(flow_config.get("sobolev_alpha", default_flow.sobolev_alpha)),
            "geodesic_interpolation": str(
                flow_config.get("geodesic_interpolation", default_flow.geodesic_interpolation)
            ),
        },
    )
    policy = PolicyFactory.create(spec, simulator, planner_config)
    policy.network.load_state_dict(state_dict)

    policy.network.eval()
    policy.network.to(device)

    policy.reset()
    return policy


def checkpoint_policy_type(model_dir: str) -> str:
    """The policy type a DAgger checkpoint was trained as."""
    return torch.load(model_dir, map_location="cpu", weights_only=True)["policy_type"]
