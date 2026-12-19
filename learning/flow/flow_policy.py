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
from learning.manifolds.embedded_manifold import INFERENCE_PROJECTION_TOL, EmbeddedManifold, GeodesicTargetBatch
from learning.flow.flow_velocity_net import FlowVelocityNet
from planning.projector.trajectory_projector import TrajectoryProjector


@dataclass(frozen=True)
class CorrectionResult:
    """A corrected chunk of physical positions and, when a safety projection made it, the jerks executing it."""

    positions: np.ndarray
    actions: np.ndarray | None = None


Correction = Callable[[np.ndarray], CorrectionResult]


class FlowPolicy(ActionPolicy):
    """Conditional flow-matching policy with Euler ODE inference over chunks of joint positions.

    Supports both Euclidean ambient space (``EuclideanManifold``) and embedded Riemannian constraint manifolds
    (``SurfaceConstraintManifold``, ``ObstacleSurfaceManifold``) via the injected ``manifold`` (Chen & Lipman, 2024,
    Sec. 3.2). Because only ``velocity_net`` holds learned weights, ``flow``, ``maniflow``, ``surfacesafeflow``, and
    ``obstaclemaniflow`` expose the exact same ``network`` parameter tree.

    Every Euler step retracts ``x`` onto ``M`` via ``pi(x)``, evaluates ``velocity_net`` and tangent-cone projection
    at ``pi(x)`` (``u_bar_t(x) = P_{T_{pi(x)}^{cone} M}(v_theta(pi(x), t))``, Chen & Lipman, ICLR 2024, Eq. 27),
    retracts the stepped point onto ``M`` (App. H), and passes the proposal through ``correct``. The jerks executing
    the final chunk come from ``tracker``; an outer ``SafeFlowMPCPolicy`` passes ``tracker=None``.
    """

    def __init__(
        self,
        velocity_net: FlowVelocityNet,
        manifold: EmbeddedManifold,
        tracker: TrajectoryProjector | None,
        history_length: int,
        execution_horizon: int,
        training_preparer: FlowTrainingPreparer | None = None,
    ) -> None:
        self.velocity_net = velocity_net
        self.manifold = manifold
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
        if extras is not None and "precomputed_t" in extras:
            target_batch = GeodesicTargetBatch(
                x_t=extras["x_t"],
                target_velocity=extras["target_velocity"],
                proj_jacobian=extras.get("proj_jacobian"),
                proj_left_op=extras.get("proj_left_op"),
                metric_matrix=extras.get("metric_matrix"),
            )
            return self.velocity_net.compute_loss(
                observation_features(observation_dict),
                targets,
                manifold=self.manifold,
                precomputed_t=extras["precomputed_t"],
                precomputed_target=target_batch,
            )
        anchor_q = self._joint_positions(observation_dict).to(device=targets.device, dtype=targets.dtype)
        paths = None if extras is None else extras.get("paths")
        conditional_knots = None if extras is None else extras.get("conditional_knots")
        path_slopes = None if extras is None else extras.get("path_slopes")
        conditional_slopes = None if extras is None else extras.get("conditional_slopes")
        return self.velocity_net.compute_loss(
            observation_features(observation_dict),
            targets,
            paths,
            manifold=self.manifold,
            anchor_q=anchor_q,
            conditional_knots=conditional_knots,
            path_slopes=path_slopes,
            conditional_slopes=conditional_slopes,
        )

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

    def reset(self) -> None:
        """Start of a new episode: clears any stateful submodules and tracker state."""
        self.velocity_net.reset()
        if self.tracker is not None:
            self.tracker.reset()

    def notify_external_step(self) -> None:
        """Clear stale tracker warm-start state after an external (expert) block."""
        if self.tracker is not None:
            self.tracker.reset()

    def decode_state(self, observation_dict: Mapping[str, torch.Tensor]) -> np.ndarray:
        """Plant state vector ``[q, v, a]`` of the single observed system."""
        return observation_dict["observation.state"][0].detach().cpu().numpy().astype(float)

    @torch.no_grad()
    def integrate(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        correct: Correction,
        initial: np.ndarray | None = None,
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
            t = torch.full((1,), float(step) * dt, device=obs_cond.device, dtype=obs_cond.dtype)
            x_on, project_cone = self.manifold.project_for_step(x, scale_t, tol=INFERENCE_PROJECTION_TOL)
            velocity = net.predict_velocity(x_on.flatten(1), obs_cond, t).view_as(x_on)
            # Evaluate the vector field and tangent-cone projection at pi(x) (Chen & Lipman, Eq. 27), then retract onto M.
            v_tan = project_cone(velocity)
            x_step = self.manifold.retract(x_on + dt * v_tan, scale_t)
            corrected = correct(x_step[0].detach().cpu().numpy() * scale_np)
            last_actions = corrected.actions
            x = torch.as_tensor(corrected.positions / scale_np, device=obs_cond.device, dtype=obs_cond.dtype).unsqueeze(0)
        return CorrectionResult(positions=(x[0].detach().cpu().numpy() * scale_np).astype(float), actions=last_actions)

    @torch.no_grad()
    def select_action(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self.tracker is None:
            raise RuntimeError(
                "This flow policy has no tracker to execute its positions with; its safe flow policy selects the action."
            )

        positions = self.integrate(observation_dict, lambda proposal: CorrectionResult(positions=proposal)).positions
        self.tracker.begin_tick()
        return torch.as_tensor(
            self.tracker.project(self.decode_state(observation_dict), positions).actions, dtype=torch.float32
        ).unsqueeze(0)
