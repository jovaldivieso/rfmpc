from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from learning.models.action_policy import ActionPolicy, observation_features
from learning.models.embedded_manifold import EmbeddedManifold
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.flow_velocity_net import FlowVelocityNet
from learning.models.pose_guidance import PoseGuidance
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
    (``SurfaceConstraintManifold``) via the injected ``manifold`` (Chen & Lipman, 2023, Sec. 3.2). Non-persistent
    manifold buffers ensure ``flow`` and ``maniflow`` share identical ``state_dict()`` parameter keys.

    Every Euler step of inference projects the velocity onto ``T_x M``, projects the point onto ``M`` (App. H), and moves
    the proposal toward the goal pose (``guidance``), projected again (identities in Euclidean space). The jerks that execute it come from
    ``tracker``; the inner policy of a safe flow policy has no tracker (``None``).
    """

    def __init__(
        self,
        action_dim: int,
        cond_dim: int,
        history_length: int,
        execution_horizon: int,
        guidance: PoseGuidance,
        tracker: TrajectoryProjector | None,
        prediction_horizon: int = 16,
        unet_dim: int = 32,
        unet_dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        num_inference_steps: int = 10,
        action_scale: Sequence[float] | torch.Tensor | None = None,
        manifold: EmbeddedManifold | None = None,
    ):
        super().__init__()
        self._history_length = int(history_length)
        self._execution_horizon = int(execution_horizon)
        self.guidance = guidance
        self.tracker = tracker
        self.manifold: EmbeddedManifold = EuclideanManifold() if manifold is None else manifold

        self.velocity_net = FlowVelocityNet(
            action_dim=action_dim,
            obs_cond_dim=int(cond_dim),
            prediction_horizon=prediction_horizon,
            unet_dim=unet_dim,
            unet_dim_mults=unet_dim_mults,
            num_inference_steps=num_inference_steps,
            action_scale=action_scale,
        )

    def compute_loss(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        positions: torch.Tensor,
        paths: torch.Tensor | None = None,
        conditional_knots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        anchor_q = self._joint_positions(observation_dict).to(device=positions.device, dtype=positions.dtype)
        return self.velocity_net.compute_loss(
            observation_features(observation_dict),
            positions,
            paths,
            manifold=self.manifold,
            anchor_q=anchor_q,
            conditional_knots=conditional_knots,
        )

    @property
    def requires_conditional_samples(self) -> bool:
        return not self.manifold.simulation_free

    def _joint_positions(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return observation_dict["observation.state"][:, : self.velocity_net.action_dim]

    @property
    def history_length(self) -> int:
        return self._history_length

    @property
    def execution_horizon(self) -> int:
        return self._execution_horizon

    @property
    def network(self) -> nn.Module:
        return self

    def reset(self, start_distance: float | None = None) -> None:
        """Start of a new episode: clears any stateful submodules, guidance, and tracker state."""
        self.velocity_net.reset()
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

    def state(self, observation_dict: Mapping[str, torch.Tensor]) -> np.ndarray:
        """The plant state of the one observation (the guidance and the projection start from it)."""
        return observation_dict["observation.state"][0].detach().cpu().numpy().astype(float)

    def guide(self, observation_dict: Mapping[str, torch.Tensor], proposal: np.ndarray) -> np.ndarray:
        """The proposed chunk of positions (H, n) of one observation moved toward the goal."""
        return self.guidance.guide(
            observation_dict["observation.environment_state"][0].detach().cpu().numpy().astype(float),
            self.state(observation_dict),
            proposal,
        )

    @torch.no_grad()
    def integrate(
        self, observation_dict: Mapping[str, torch.Tensor], correct: Correction, initial: np.ndarray | None = None
    ) -> CorrectionResult:
        """Euler integration of the flow for the one observation in ``observation_dict``, from the physical chunk
        ``initial`` (H, n) or from a base sample of the manifold around the current joint positions. Every step's
        proposal, in physical units, is replaced by ``correct(proposal)``."""
        net = self.velocity_net
        obs_cond = observation_features(observation_dict)
        net.require_one_system(obs_cond)
        scale_t = net.action_scale.to(device=obs_cond.device, dtype=obs_cond.dtype)
        scale_np = scale_t.detach().cpu().numpy()
        if initial is None:
            anchor = self._joint_positions(observation_dict).to(device=obs_cond.device, dtype=obs_cond.dtype)
            anchor_norm = (anchor / scale_t).unsqueeze(1).expand(1, net.prediction_horizon, net.action_dim)
            x = self.manifold.sample_base(anchor_norm, scale_t)
        else:
            x = torch.as_tensor(initial / scale_np, device=obs_cond.device, dtype=obs_cond.dtype).unsqueeze(0)

        dt = 1.0 / float(net.num_inference_steps)
        last_actions: np.ndarray | None = None
        for step in range(net.num_inference_steps):
            t = torch.full((1,), step * dt, device=obs_cond.device, dtype=obs_cond.dtype)
            velocity = net.predict_velocity(x.flatten(1), obs_cond, t).view_as(x)
            x_step = self.manifold.project(x + dt * self.manifold.project_tangent(x, velocity, scale_t), scale_t)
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
            return self.manifold.project_positions(self.guide(observation_dict, proposal), self.velocity_net.action_scale)

        positions = self.integrate(observation_dict, guided).positions
        self.tracker.begin_tick()
        return torch.as_tensor(
            self.tracker.project(self.state(observation_dict), positions).actions, dtype=torch.float32
        ).unsqueeze(0)
