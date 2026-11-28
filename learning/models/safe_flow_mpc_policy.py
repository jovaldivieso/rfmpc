"""Wrapped flow policy with receding-horizon MPC safety projection (SafeFlowMPC)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from learning.models.action_policy import ActionPolicy, observation_features
from learning.models.flow_policy import CorrectionResult, FlowPolicy
from planning.projector.trajectory_projector import TrajectoryProjector


class SafeFlowMPCPolicy(ActionPolicy):
    """Wraps a ``FlowPolicy`` (Euclidean or Riemannian) with safety projection at every inference step (SafeFlowMPC).

    Loss and reset delegate to the inner ``FlowPolicy``. ``select_action`` integrates the flow over the chunk of
    positions with ``FlowPolicy.integrate``: after every flow step (tangent-projected and projected onto its manifold),
    the proposal is guided toward the goal, projected onto ``inner_policy.manifold``, and projected onto the safe set
    by ``TrajectoryProjector``.

    The integration starts from the previous tick's safe positions shifted forward by ``execution_horizon`` control
    periods (projected onto ``inner_policy.manifold``), or on the first tick from the safe projection nearest to the
    coasting arm.
    """

    def __init__(self, inner_policy: FlowPolicy, projector: TrajectoryProjector) -> None:
        super().__init__()
        self.inner_policy = inner_policy
        self.projector = projector

    def reset(self, start_distance: float | None = None) -> None:
        if start_distance is None:
            self.inner_policy.reset()
        else:
            self.inner_policy.reset(start_distance=start_distance)
        # The projector carries its own persistent primal/dual warm-start state across calls: without clearing it
        # here, a new episode's first solve would warm start from the previous episode's unrelated final trajectory.
        self.projector.reset()

    def notify_external_step(self) -> None:
        """Clear stale projector warm-start and cached chunk after an external (expert) block while preserving guidance ``d_0``."""
        self.projector.reset()

    def compute_loss(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        positions: torch.Tensor,
        paths: torch.Tensor | None = None,
        conditional_knots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.inner_policy.compute_loss(observation_dict, positions, paths, conditional_knots)

    @property
    def requires_conditional_samples(self) -> bool:
        return self.inner_policy.requires_conditional_samples

    def _initial_chunk(self, state: np.ndarray) -> np.ndarray:
        """The safe positions the flow integration starts from."""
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
        return self.inner_policy

    @property
    def requires_safe_paths(self) -> bool:
        return True

    @torch.no_grad()
    def select_action(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        inner = self.inner_policy
        inner.velocity_net.require_one_system(observation_features(observation_dict))
        self.projector.begin_tick()
        state = inner.state(observation_dict)

        def on_surface(positions: np.ndarray) -> np.ndarray:
            return inner.manifold.project_positions(positions, inner.velocity_net.action_scale)

        def project(proposal: np.ndarray) -> CorrectionResult:
            projection = self.projector.project(state, on_surface(inner.guide(observation_dict, proposal)))
            return CorrectionResult(positions=projection.positions, actions=projection.actions)

        result = inner.integrate(observation_dict, project, initial=on_surface(self._initial_chunk(state)))
        assert result.actions is not None
        return torch.as_tensor(result.actions, dtype=torch.float32).unsqueeze(0)
