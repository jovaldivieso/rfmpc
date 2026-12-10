from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any

import torch

from learning.flow.flow_config import FlowConfig
from learning.flow.flow_training_preparer import FlowTrainingPreparer
from learning.flow.unet_config import UnetConfig
from learning.action_policy import ActionPolicy
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.flow.flow_policy import FlowPolicy
from learning.flow.flow_velocity_net import FlowVelocityNet
from learning.flow.nullspace_conflict_resolver import NullspaceConflictResolver
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.policy_spec import PolicySpec
from learning.flow.pose_guidance import PoseGuidance
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.flow.safe_source import select_projector_class
from learning.policy_variant import POLICY_VARIANTS, PolicyVariant
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

PolicyBuilder = Callable[[PolicySpec, TripleIntegratorBase, Mapping[str, Any]], ActionPolicy]


def build_policy_variant(
    spec: PolicySpec,
    simulator: TripleIntegratorBase,
    planner_config: Mapping[str, Any],
    variant: PolicyVariant,
) -> ActionPolicy:
    """Build any ``(manifold x safety_filter)`` flow policy combination from one shared construction path."""
    proj_cfg = ProjectionConfig.from_mapping(planner_config)
    if (variant.use_manifold or variant.use_surface_projector) and simulator.surface is None:
        raise ValueError(
            f"Policy type '{spec.policy_type}' requires a system with an attached 'surface' model."
        )
    params = spec.policy_params
    default_unet = UnetConfig()
    default_flow = FlowConfig()
    manifold = (
        ManifoldFactory.create_for_system(
            simulator,
            trajectory_metric=str(params.get("trajectory_metric", default_flow.trajectory_metric)),
            sobolev_alpha=float(params.get("sobolev_alpha", default_flow.sobolev_alpha)),
            include_obstacles=variant.use_obstacle_manifold,
            geodesic_interpolation=str(params.get("geodesic_interpolation", default_flow.geodesic_interpolation)),
        )
        if variant.use_manifold
        else EuclideanManifold()
    )
    velocity_net = FlowVelocityNet(
        position_dim=spec.position_dim,
        obs_cond_dim=spec.cond_dim,
        prediction_horizon=spec.prediction_horizon,
        unet_dim=int(params.get("unet_dim", default_unet.dim)),
        unet_dim_mults=tuple(int(m) for m in params.get("unet_dim_mults", default_unet.dim_mults)),
        num_inference_steps=int(params.get("num_inference_steps", default_flow.num_inference_steps)),
        position_scale=spec.position_scale,
    )
    reuse_safe_targets = planner_config.get("horizon") == spec.prediction_horizon
    training_preparer = FlowTrainingPreparer(
        simulator=simulator,
        planner_config=planner_config,
        manifold=manifold,
        prediction_horizon=spec.prediction_horizon,
        position_scale=torch.as_tensor(spec.position_scale, dtype=torch.float32),
        use_safe_paths=variant.use_safety_filter,
        reuse_safe_targets=reuse_safe_targets,
        use_surface_projector=variant.use_surface_projector,
        use_dynamics_only_projector=variant.use_dynamics_only_projector,
    )
    use_guidance = bool(params.get("use_guidance", default_flow.use_guidance))
    use_conflict_resolver = bool(params.get("use_conflict_resolver", default_flow.use_conflict_resolver))
    guidance = (
        PoseGuidance(
            simulator,
            spec.prediction_horizon,
            manifold=manifold,
            position_scale=velocity_net.position_scale,
        )
        if use_guidance
        else None
    )
    if variant.use_safety_filter:
        projector_cls = select_projector_class(
            use_surface_projector=variant.use_surface_projector,
            use_dynamics_only_projector=variant.use_dynamics_only_projector,
        )
        projector = projector_cls(
            simulator,
            proj_cfg,
            horizon=spec.prediction_horizon,
            tick_steps=spec.execution_horizon,
        )
        inner = FlowPolicy(
            velocity_net=velocity_net,
            manifold=manifold,
            guidance=guidance,
            tracker=None,
            history_length=spec.history_length,
            execution_horizon=spec.execution_horizon,
        )
        conflict_resolver = (
            NullspaceConflictResolver(simulator, manifold, velocity_net.position_scale)
            if use_conflict_resolver
            else None
        )
        return SafeFlowMPCPolicy(
            inner,
            projector,
            conflict_resolver=conflict_resolver,
            training_preparer=training_preparer,
        )

    tracker = TrajectoryProjector(
        simulator,
        proj_cfg,
        horizon=spec.prediction_horizon,
        safe=False,
        tick_steps=spec.execution_horizon,
    )
    return FlowPolicy(
        velocity_net=velocity_net,
        manifold=manifold,
        guidance=guidance,
        tracker=tracker,
        history_length=spec.history_length,
        execution_horizon=spec.execution_horizon,
        training_preparer=training_preparer,
    )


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
    def create(
        spec: PolicySpec, simulator: TripleIntegratorBase, planner_config: Mapping[str, Any]
    ) -> ActionPolicy:
        try:
            builder = POLICY_REGISTRY[spec.policy_type]
        except KeyError as exc:
            raise ValueError(f"Unknown policy type '{spec.policy_type}'. Available: {sorted(POLICY_REGISTRY)}") from exc
        return builder(spec, simulator, planner_config)
