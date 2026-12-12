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
from learning.manifolds.embedded_manifold import INFERENCE_PROJECTION_TOL
from planning.projector.trajectory_projector import TrajectoryProjector


class SafeFlowMPCPolicy(ActionPolicy):
    """Wraps a ``FlowPolicy`` (Euclidean or Riemannian) with safety projection at every inference step (SafeFlowMPC).

    Loss and reset delegate to ``inner_policy``. ``select_action`` integrates the flow over the chunk of positions via
    ``FlowPolicy.integrate``: after every flow step (tangent-projected and projected onto its manifold), the proposal
    is projected onto the safe set by ``TrajectoryProjector``.

    Integration starts from the previous tick's safe positions shifted forward by ``execution_horizon`` control
    periods (projected onto ``inner_policy.manifold``), or on the first tick from the safe projection nearest to the
    coasting arm.
    """

    def __init__(
        self,
        inner_policy: FlowPolicy,
        projector: TrajectoryProjector,
        training_preparer: FlowTrainingPreparer | None = None,
    ) -> None:
        self.inner_policy = inner_policy
        self.projector = projector
        self._training_preparer = training_preparer

    def reset(self) -> None:
        self.inner_policy.reset()
        # The projector carries persistent primal/dual warm-start state across calls: clearing it here prevents a new
        # episode's first solve from warm-starting from the previous episode's unrelated final trajectory.
        self.projector.reset()

    def notify_external_step(self) -> None:
        """Clear stale projector warm-start state after an external (expert) block."""
        self.projector.reset()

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
        return dict(self.inner_policy.checkpoint_metadata())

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

        initial_chunk = inner.manifold.project_positions(
            self._initial_chunk(state), inner.velocity_net.position_scale, tol=INFERENCE_PROJECTION_TOL
        )

        def project(proposal: np.ndarray) -> CorrectionResult:
            projection = self.projector.project(state, proposal)
            return CorrectionResult(positions=projection.positions, actions=projection.actions)

        result = inner.integrate(observation_dict, project, initial=initial_chunk)
        assert result.actions is not None
        return torch.as_tensor(result.actions, dtype=torch.float32).unsqueeze(0)
