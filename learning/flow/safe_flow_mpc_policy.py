"""Wrapped flow policy with receding-horizon MPC safety projection (SafeFlowMPC)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from learning.flow.flow_training_preparer import FlowTrainingPreparer
from learning.action_policy import ActionPolicy, PreparedTrainingData, observation_features
from learning.flow.flow_policy import CorrectionResult, FlowPolicy
from learning.flow.nullspace_conflict_resolver import NullspaceConflictResolver
from learning.manifolds.embedded_manifold import INFERENCE_PROJECTION_TOL
from planning.projector.trajectory_projector import TrajectoryProjector


class SafeFlowMPCPolicy(ActionPolicy):
    """Wraps a ``FlowPolicy`` (Euclidean or Riemannian) with safety projection at every inference step (SafeFlowMPC).

    Loss and reset delegate to ``inner_policy``. ``select_action`` integrates the flow over the chunk of positions via
    ``FlowPolicy.integrate``: after every flow step (tangent-projected and projected onto its manifold), the proposal
    is guided toward the goal, projected onto ``inner_policy.manifold``, resolved against active safety-boundary
    conflicts by ``conflict_resolver`` (when supplied), and projected onto the safe set by ``TrajectoryProjector``.

    Integration starts from the previous tick's safe positions shifted forward by ``execution_horizon`` control
    periods (projected onto ``inner_policy.manifold``), or on the first tick from the safe projection nearest to the
    coasting arm.
    """

    def __init__(
        self,
        inner_policy: FlowPolicy,
        projector: TrajectoryProjector,
        conflict_resolver: NullspaceConflictResolver | None = None,
        training_preparer: FlowTrainingPreparer | None = None,
    ) -> None:
        self.inner_policy = inner_policy
        self.projector = projector
        self.conflict_resolver = conflict_resolver
        self._training_preparer = training_preparer

    def reset(self, start_distance: float | None = None) -> None:
        if start_distance is None:
            self.inner_policy.reset()
        else:
            self.inner_policy.reset(start_distance=start_distance)
        # The projector carries persistent primal/dual warm-start state across calls: clearing it here prevents a new
        # episode's first solve from warm-starting from the previous episode's unrelated final trajectory.
        self.projector.reset()
        if self.conflict_resolver is not None:
            self.conflict_resolver.reset()

    def notify_external_step(self) -> None:
        """Clear stale projector warm-start and cached chunk after an external (expert) block while preserving guidance ``d_0``."""
        self.projector.reset()
        if self.conflict_resolver is not None:
            self.conflict_resolver.notify_external_step()

    def compute_loss(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        targets: torch.Tensor,
        extras: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.inner_policy.compute_loss(observation_dict, targets, extras)

    def prepare_training_data(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        num_workers: int,
        seed: int,
    ) -> PreparedTrainingData:
        if self._training_preparer is None:
            return PreparedTrainingData()
        return self._training_preparer.prepare_training_data(
            dataset_size, load_slice, dataset_root, position_dim, num_workers, seed
        )

    def checkpoint_metadata(self) -> dict[str, Any]:
        meta = dict(self.inner_policy.checkpoint_metadata())
        flow_meta = dict(meta.get("flow_config", {}))
        flow_meta["use_conflict_resolver"] = self.conflict_resolver is not None
        meta["flow_config"] = flow_meta
        return meta

    def checkpoint_architecture_metadata(self) -> dict[str, Any]:
        return self.inner_policy.checkpoint_architecture_metadata()

    def _initial_chunk(self, state: np.ndarray) -> np.ndarray:
        """Safe initial position chunk from shifted previous plan or nearest coasting projection."""
        chunk = self.projector.next_chunk_guess()
        if chunk is not None:
            return chunk
        sim = self.projector.sim
        coasting = sim.rollout_positions(state, np.zeros((self.projector.tracked_horizon, sim.nu)))[1:]
        return self.projector.project(state, coasting).positions

    @property
    def history_length(self) -> int:
        return self.inner_policy.history_length

    @property
    def execution_horizon(self) -> int:
        return self.inner_policy.execution_horizon

    @property
    def network(self) -> nn.Module:
        return self.inner_policy.network

    @torch.no_grad()
    def select_action(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        inner = self.inner_policy
        inner.velocity_net.require_one_system(observation_features(observation_dict))
        self.projector.begin_tick()
        state = inner.decode_state(observation_dict)

        def on_surface(positions: np.ndarray) -> np.ndarray:
            return inner.manifold.retract_positions(positions, inner.velocity_net.position_scale)

        initial_chunk = inner.manifold.project_positions(
            self._initial_chunk(state), inner.velocity_net.position_scale, tol=INFERENCE_PROJECTION_TOL
        )
        resolver = self.conflict_resolver
        goal: np.ndarray | None = None
        if resolver is not None:
            sim = self.projector.sim
            env_state = observation_dict["observation.environment_state"][0].detach().cpu().numpy().astype(float)
            goal = sim.observation_from_policy(env_state, state)[: sim.goal_dim]
            resolver.begin_tick(state, goal)

        current_on = [initial_chunk]

        def set_origin(origin: np.ndarray) -> None:
            current_on[0] = origin

        def project(proposal: np.ndarray) -> CorrectionResult:
            guided = inner.guide(observation_dict, proposal)
            x_task = proposal if guided is proposal else on_surface(guided)
            if resolver is not None:
                assert goal is not None
                x_prop = resolver.resolve_proposal(current_on[0], x_task, goal)
                projection = self.projector.project(state, x_prop)
                resolver.record_projection(current_on[0], x_prop, projection.positions)
            else:
                projection = self.projector.project(state, x_task)
            return CorrectionResult(positions=projection.positions, actions=projection.actions)

        result = inner.integrate(observation_dict, project, initial=initial_chunk, on_origin=set_origin)
        if resolver is not None:
            resolver.end_tick()
        assert result.actions is not None
        return torch.as_tensor(result.actions, dtype=torch.float32).unsqueeze(0)
