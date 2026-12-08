from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from learning.flow.flow_training_preparer import FlowTrainingPreparer
from learning.action_policy import ActionPolicy, PreparedTrainingData, observation_features
from learning.manifolds.embedded_manifold import INFERENCE_PROJECTION_TOL, EmbeddedManifold
from learning.flow.flow_velocity_net import FlowVelocityNet
from learning.flow.pose_guidance import PoseGuidance
from planning.projector.trajectory_projector import TrajectoryProjector


@dataclass(frozen=True)
class CorrectionResult:
    """A corrected chunk of physical positions and, when a safety projection made it, the jerks executing it."""

    positions: np.ndarray
    actions: np.ndarray | None = None


Correction = Callable[[np.ndarray], CorrectionResult | np.ndarray]


class FlowPolicy(ActionPolicy):
    """Conditional flow-matching policy with Euler ODE inference over chunks of joint positions.

    Supports both Euclidean ambient space (``EuclideanManifold``) and embedded Riemannian constraint manifolds
    (``SurfaceConstraintManifold``) via the injected ``manifold`` (Chen & Lipman, 2024, Sec. 3.2). Because only
    ``velocity_net`` holds learned weights, ``flow``, ``maniflow``, ``safeflow``, and ``safemaniflow`` expose the
    exact same ``network`` parameter tree.

    Every Euler step retracts ``x`` onto ``M`` via ``pi(x)``, evaluates ``velocity_net`` and tangent-cone projection
    at ``pi(x)`` (``u_bar_t(x) = P_{T_{pi(x)}^{cone} M}(v_theta(pi(x), t))``, Chen & Lipman, ICLR 2024, Eq. 27),
    retracts the stepped point onto ``M`` (App. H), and applies ``correct`` (goal guidance projected back onto ``M``,
    plus safety projection when wrapped). The jerks executing the final chunk come from ``tracker``; an outer
    ``SafeFlowMPCPolicy`` passes ``tracker=None``.
    """

    def __init__(
        self,
        velocity_net: FlowVelocityNet,
        manifold: EmbeddedManifold,
        guidance: PoseGuidance | None,
        tracker: TrajectoryProjector | None,
        history_length: int,
        execution_horizon: int,
        training_preparer: FlowTrainingPreparer | None = None,
    ) -> None:
        self.velocity_net = velocity_net
        self.manifold = manifold
        self.guidance = guidance
        self.tracker = tracker
        self._history_length = int(history_length)
        self._execution_horizon = int(execution_horizon)
        self._training_preparer = training_preparer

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
        return {
            "unet": {
                "dim": int(self.velocity_net.unet_dim),
                "dim_mults": list(self.velocity_net.unet_dim_mults),
            },
            "flow_config": {
                "num_inference_steps": int(self.velocity_net.num_inference_steps),
                "position_scale": self.velocity_net.position_scale.detach().cpu().tolist(),
                "use_guidance": self.guidance is not None,
                **self.manifold.metric_config(),
            },
        }

    def checkpoint_architecture_metadata(self) -> dict[str, Any]:
        return {
            "unet": {
                "dim": int(self.velocity_net.unet_dim),
                "dim_mults": list(self.velocity_net.unet_dim_mults),
            },
        }

    def compute_loss(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        targets: torch.Tensor,
        extras: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        anchor_q = self._joint_positions(observation_dict).to(device=targets.device, dtype=targets.dtype)
        paths = None if extras is None else extras.get("paths")
        conditional_knots = None if extras is None else extras.get("conditional_knots")
        return self.velocity_net.compute_loss(
            observation_features(observation_dict),
            targets,
            paths,
            manifold=self.manifold,
            anchor_q=anchor_q,
            conditional_knots=conditional_knots,
        )

    def build_tangent_projector(self, q_norm: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Tangent projector ``P_{T_{q_norm} M}`` using the policy's normalized position scale."""
        return self.manifold.build_tangent_projector(q_norm, self.velocity_net.position_scale)

    def _joint_positions(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return observation_dict["observation.state"][:, : self.velocity_net.position_dim]

    @property
    def history_length(self) -> int:
        return self._history_length

    @property
    def execution_horizon(self) -> int:
        return self._execution_horizon

    @property
    def network(self) -> nn.Module:
        return self.velocity_net

    def reset(self, start_distance: float | None = None) -> None:
        """Start of a new episode: clears any stateful submodules, guidance, and tracker state."""
        self.velocity_net.reset()
        if self.guidance is not None:
            if start_distance is None:
                self.guidance.reset()
            else:
                self.guidance.reset(start_distance=start_distance)
        if self.tracker is not None:
            self.tracker.reset()

    def notify_external_step(self) -> None:
        """Clear stale tracker warm-start state after an external (expert) block without resetting guidance ``d_0``."""
        if self.tracker is not None:
            self.tracker.reset()

    def decode_state(self, observation_dict: Mapping[str, torch.Tensor]) -> np.ndarray:
        """Plant state vector ``[q, v, a]`` of the single observed system."""
        return observation_dict["observation.state"][0].detach().cpu().numpy().astype(float)

    def guide(self, observation_dict: Mapping[str, torch.Tensor], proposal: np.ndarray) -> np.ndarray:
        """Move the proposed chunk of positions ``(H, n)`` toward the goal pose."""
        if self.guidance is None:
            return proposal
        return self.guidance.guide(
            observation_dict["observation.environment_state"][0].detach().cpu().numpy().astype(float),
            self.decode_state(observation_dict),
            proposal,
        )

    @torch.no_grad()
    def integrate(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        correct: Correction,
        initial: np.ndarray | None = None,
        *,
        on_origin: Callable[[np.ndarray], None] | None = None,
    ) -> CorrectionResult:
        """Euler integration of the flow for the single observation in ``observation_dict``, from the physical chunk
        ``initial (H, n)`` or a manifold base sample around the current joint positions. Each step retracts the current
        iterate onto ``M``, evaluates ``u_bar_t(x) = P_{T_{pi(x)}^{cone} M}(v_theta(pi(x), t))`` (Chen & Lipman,
        ICLR 2024, Eq. 27), and retracts onto ``M`` before calling ``correct(proposal)``."""
        net = self.velocity_net
        obs_cond = observation_features(observation_dict)
        net.require_one_system(obs_cond)
        scale_t = net.position_scale.to(device=obs_cond.device, dtype=obs_cond.dtype)
        scale_np = scale_t.detach().cpu().numpy()
        if initial is None:
            anchor = self._joint_positions(observation_dict).to(device=obs_cond.device, dtype=obs_cond.dtype)
            anchor_norm = (anchor / scale_t).unsqueeze(1).expand(1, net.prediction_horizon, net.position_dim)
            x = self.manifold.sample_base(anchor_norm, scale_t)
        else:
            x = torch.as_tensor(initial / scale_np, device=obs_cond.device, dtype=obs_cond.dtype).unsqueeze(0)

        dt = 1.0 / float(net.num_inference_steps)
        last_actions: np.ndarray | None = None
        for step in range(net.num_inference_steps):
            t = torch.full((1,), step * dt, device=obs_cond.device, dtype=obs_cond.dtype)
            x_on = self.manifold.project(x, scale_t, tol=INFERENCE_PROJECTION_TOL)
            if on_origin is not None:
                on_origin((x_on[0].detach().cpu().numpy() * scale_np).astype(float))
            velocity = net.predict_velocity(x_on.flatten(1), obs_cond, t).view_as(x_on)
            # Evaluate the vector field and tangent-cone projection at pi(x) (Chen & Lipman, Eq. 27), then retract onto M.
            v_tan = self.manifold.project_tangent_cone(x_on, velocity, scale_t)
            x_step = self.manifold.retract(x_on + dt * v_tan, scale_t)
            corrected = correct(x_step[0].detach().cpu().numpy() * scale_np)
            if isinstance(corrected, CorrectionResult):
                last_actions = corrected.actions
                corrected = corrected.positions
            x = torch.as_tensor(corrected / scale_np, device=obs_cond.device, dtype=obs_cond.dtype).unsqueeze(0)
        return CorrectionResult(positions=(x[0].detach().cpu().numpy() * scale_np).astype(float), actions=last_actions)

    @torch.no_grad()
    def select_action(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self.tracker is None:
            raise RuntimeError(
                "This flow policy has no tracker to execute its positions with; its safe flow policy selects the action."
            )

        def guided(proposal: np.ndarray) -> np.ndarray:
            moved = self.guide(observation_dict, proposal)
            return (
                proposal
                if moved is proposal
                else self.manifold.retract_positions(moved, self.velocity_net.position_scale)
            )

        positions = self.integrate(observation_dict, guided).positions
        self.tracker.begin_tick()
        return torch.as_tensor(
            self.tracker.project(self.decode_state(observation_dict), positions).actions, dtype=torch.float32
        ).unsqueeze(0)
