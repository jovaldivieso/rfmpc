from __future__ import annotations

import functools
from typing import Any, Callable, Mapping

from learning.models.action_policy import ActionPolicy
from learning.models.flow_policy import FlowPolicy
from learning.models.policy_spec import PolicySpec
from learning.models.pose_guidance import PoseGuidance
from learning.models.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.models.surface_constraint_manifold import build_manifold_for_system
from learning.policy_variant import POLICY_VARIANTS, PolicyVariant
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.triple_integrator_base import TripleIntegratorBase

PolicyBuilder = Callable[[PolicySpec, TripleIntegratorBase, Mapping[str, Any]], ActionPolicy]


def build_policy_variant(
    spec: PolicySpec,
    simulator: TripleIntegratorBase,
    planner_config: Mapping[str, Any],
    variant: PolicyVariant,
) -> ActionPolicy:
    """Build any ``(manifold x safety_filter)`` flow policy combination from one shared construction path."""
    proj_cfg = ProjectionConfig.from_mapping(planner_config)
    if variant.use_manifold and simulator.surface is None:
        raise ValueError(
            f"Policy type '{spec.policy_type}' requires a system with an attached 'surface' model."
        )
    manifold = build_manifold_for_system(simulator) if variant.use_manifold else None
    if variant.use_safety_filter:
        projector = TrajectoryProjector(
            simulator,
            proj_cfg,
            horizon=spec.prediction_horizon,
            tick_steps=spec.execution_horizon,
            enforce_surface=spec.enforce_surface,
        )
        tracker: TrajectoryProjector | None = None
    else:
        projector = None
        tracker = TrajectoryProjector(
            simulator,
            proj_cfg,
            horizon=spec.prediction_horizon,
            safe=False,
            tick_steps=spec.execution_horizon,
        )

    inner = FlowPolicy(
        action_dim=spec.action_dim,
        cond_dim=spec.cond_dim,
        history_length=spec.history_length,
        execution_horizon=spec.execution_horizon,
        guidance=PoseGuidance(simulator, spec.prediction_horizon),
        tracker=tracker,
        prediction_horizon=spec.prediction_horizon,
        unet_dim=spec.unet_dim,
        unet_dim_mults=spec.unet_dim_mults,
        num_inference_steps=spec.num_inference_steps,
        action_scale=spec.action_scale,
        manifold=manifold,
    )
    return SafeFlowMPCPolicy(inner, projector) if projector is not None else inner


POLICY_REGISTRY: dict[str, PolicyBuilder] = {
    name: functools.partial(build_policy_variant, variant=variant)
    for name, variant in POLICY_VARIANTS.items()
}


class PolicyFactory:
    """Factory for policy instances."""

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(POLICY_REGISTRY.keys())

    @staticmethod
    def requires_safe_paths(policy_type: str) -> bool:
        """Whether ``policy_type`` trains along safe paths from ``SafePairs``."""
        try:
            return POLICY_VARIANTS[policy_type].use_safety_filter
        except KeyError as exc:
            raise ValueError(f"Unknown policy type '{policy_type}'. Available: {sorted(POLICY_VARIANTS)}") from exc

    @staticmethod
    def create(
        spec: PolicySpec, simulator: TripleIntegratorBase, planner_config: Mapping[str, Any]
    ) -> ActionPolicy:
        try:
            builder = POLICY_REGISTRY[spec.policy_type]
        except KeyError as exc:
            raise ValueError(f"Unknown policy type '{spec.policy_type}'. Available: {sorted(POLICY_REGISTRY)}") from exc
        return builder(spec, simulator, planner_config)
