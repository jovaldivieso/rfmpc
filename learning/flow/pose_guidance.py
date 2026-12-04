from __future__ import annotations

import numpy as np
import torch

from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.euclidean_manifold import EuclideanManifold
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

GUIDANCE_DECAY = 10.0  # alpha of the guidance weight (SafeFlowMPC, Eq. 14)
GUIDANCE_ONSET = 0.09  # beta: the weight is 1 once the goal is closer than this fraction of the start distance
GUIDANCE_SKIP_WEIGHT = 1e-4  # closeness threshold below which guidance step < 2.5e-5 rad is omitted
MAX_GUIDANCE_STEP = 0.25  # [rad] cap on per-knot tangent-cone guidance step norm


class PoseGuidance:
    """Riemannian goal-pose guidance over chunks of joint positions on ``EmbeddedManifold``.

    Adapts SafeFlowMPC's goal guidance (Oelerich et al., 2026, Eq. 9, 13, 14) onto implicit, box-bounded manifolds
    ``M`` (own derivation for the manifold lift):

    1. For each knot ``q_k (n,)`` in the physical proposal ``(H, n)``, the ``se(3)`` goal error in the TCP frame and its
       Jacobian yield the damped Gauss-Newton step ``Delta q_k = compute_goal_step(e_k, J_k)`` in physical joint
       coordinates.
    2. Each step is projected orthogonally onto the normalized boundary tangent cone ``T_{q_k / s}^{cone} M`` via
       ``manifold.project_tangent_cone`` and scaled back to physical coordinates, then clipped in Euclidean norm at
       ``MAX_GUIDANCE_STEP = 0.25`` rad so large orientation errors do not kink the chunk or slam into joint limits.
    3. The knot weight gates on ``max(d_k, d_curr)`` (with ``d_curr`` the current TCP position distance to the goal):
       ``w_k = min(1, exp(-alpha * (max(d_k, d_curr) / d_0 - beta))) * k / H``, preventing tail knots from snapping
       before the arm itself enters the goal neighborhood.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        horizon: int,
        manifold: EmbeddedManifold | None = None,
        position_scale: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        self.sim = simulator
        self.horizon = int(horizon)
        self.manifold: EmbeddedManifold = EuclideanManifold() if manifold is None else manifold
        scale = simulator.position_scale if position_scale is None else position_scale
        self._scale_t = torch.as_tensor(scale, device="cpu", dtype=torch.float64).detach().clone()
        self._scale_np = self._scale_t.numpy()
        self._start_distance: float | None = None

    def reset(self, start_distance: float | None = None) -> None:
        """Start of an episode: pin ``d_0`` if ``start_distance`` is given, otherwise latch it on the first call."""
        self._start_distance = None if start_distance is None else max(float(start_distance), 1e-6)

    def _closeness(self, distance: np.ndarray | float) -> np.ndarray | float:
        """1 once ``distance`` is within ``GUIDANCE_ONSET`` of ``d_0``, decaying exponentially beyond it."""
        return np.minimum(1.0, np.exp(-GUIDANCE_DECAY * (np.asarray(distance, dtype=float) / self._start_distance - GUIDANCE_ONSET)))

    def guide(self, environment_state: np.ndarray, state: np.ndarray, proposal: np.ndarray) -> np.ndarray:
        """Return ``proposal (H, n)`` moved along ``T^{cone} M`` toward the observed TCP goal pose."""
        sim, horizon = self.sim, self.horizon
        goal = sim.observation_from_policy(environment_state, state)[: sim.goal_dim]
        curr_distance = float(sim.compute_goal_task_error(np.asarray(state, dtype=float)[: sim.n], goal)[2])
        if self._start_distance is None:
            self._start_distance = max(curr_distance, 1e-6)
        if float(self._closeness(curr_distance)) < GUIDANCE_SKIP_WEIGHT:
            return proposal
        errors, jacobians, distances = sim.compute_goal_task_errors_along(proposal, goal)
        steps = sim.compute_goal_step(errors, jacobians)
        weights = self._closeness(np.maximum(distances, curr_distance)) * np.arange(1, horizon + 1) / horizon
        q_norm = torch.as_tensor(proposal / self._scale_np, dtype=torch.float64)
        steps_norm = torch.as_tensor(steps / self._scale_np, dtype=torch.float64)
        steps_tan = self.manifold.project_tangent_cone(q_norm, steps_norm, self._scale_t).numpy() * self._scale_np
        step_norms = np.linalg.norm(steps_tan, axis=1, keepdims=True)
        steps_tan = steps_tan * np.minimum(1.0, MAX_GUIDANCE_STEP / np.maximum(step_norms, 1e-12))
        return proposal + weights[:, None] * steps_tan
