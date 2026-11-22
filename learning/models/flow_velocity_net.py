from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from learning.models.embedded_manifold import EmbeddedManifold
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.temporal_unet import TemporalUnet

_EUCLIDEAN_MANIFOLD = EuclideanManifold()


TIME_BETA_ALPHA = 1.5
TIME_BETA_BETA = 1.0


@dataclass(frozen=True)
class ConditionalPathSample:
    """Sampled conditional flow iterate ``x_t``, its target velocity, and the tangent projector at ``x_t``."""

    x_t: torch.Tensor
    target_velocity: torch.Tensor
    projector: Callable[[torch.Tensor], torch.Tensor]


def sample_flow_time(
    distribution: torch.distributions.Distribution,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    clamp_eps: float = 0.0,
) -> torch.Tensor:
    """Sample rectified flow times ``t = 1 - Beta(1.5, 1)`` on CPU and block-transfer to ``device``."""
    # Sampled on the CPU because the Dirichlet sampler behind Beta is not implemented on MPS; the copy must
    # block (never non_blocking=True) so temporary host memory is not freed before transfer completes.
    t = 1.0 - distribution.sample((batch_size,)).to(device=device, dtype=dtype)
    if clamp_eps > 0.0:
        t = t.clamp(0.0, 1.0 - clamp_eps)
    return t


@torch.no_grad()
def sample_conditional_path(
    positions: torch.Tensor,
    scale: torch.Tensor,
    t: torch.Tensor,
    manifold: EmbeddedManifold,
    *,
    paths: torch.Tensor | None = None,
    anchor_q: torch.Tensor | None = None,
) -> ConditionalPathSample:
    """Sample ``(x_t, target_velocity)`` on ``manifold`` along the path from a base sample around ``anchor_q`` (the
    first row of ``positions`` if None) to ``positions``, or along the piecewise linear ``paths`` (SafeFlowMPC Eq. 7)."""
    batch_size = positions.shape[0]
    if paths is not None:
        path_points = paths / scale
        segments = path_points.shape[1] - 1
        position = t * segments
        segment = position.floor().clamp(max=segments - 1).long()
        along = (position - segment).view(batch_size, 1, 1)
        rows = torch.arange(batch_size, device=positions.device)
        start, end = path_points[rows, segment], path_points[rows, segment + 1]
        x_t = manifold.retract((1.0 - along) * start + along * end, scale, iters=2)
        projector = manifold.tangent_projector_at(x_t, scale)
        return ConditionalPathSample(x_t=x_t, target_velocity=projector((end - start) * segments), projector=projector)

    q_anchor = positions[:, 0, :] if anchor_q is None else anchor_q
    x_0 = manifold.sample_base((q_anchor / scale).unsqueeze(1).expand_as(positions), scale)
    x_1 = manifold.retract(positions / scale, scale, iters=3)
    t_exp = t.view(batch_size, 1, 1)
    x_t = manifold.retract(t_exp * x_1 + (1.0 - t_exp) * x_0, scale, iters=4)
    projector = manifold.tangent_projector_at(x_t, scale)
    target_velocity = manifold.conditional_velocity(x_0, x_t, x_1, t, scale, projector)
    return ConditionalPathSample(x_t=x_t, target_velocity=target_velocity, projector=projector)


class FlowVelocityNet(nn.Module):
    """Conditional flow-matching velocity-prediction network: given a noisy chunk of actions, a conditioning vector,
    and a flow time in [0, 1], predicts the denoising velocity, trained via conditional flow matching (``compute_loss``);
    its policy integrates it.

    The network is SafeFlowMPC's temporal U-Net (``TemporalUnet``), conditioned on the flat ``obs_cond`` vector (here the
    world and the last positions) and on the flow time passed as it is, in [0, 1]. The horizon of the chunk has to be divisible by
    ``2 ** (len(unet_dim_mults) - 1)``.
    """

    def __init__(
        self,
        action_dim: int,
        obs_cond_dim: int,
        prediction_horizon: int = 16,
        unet_dim: int = 32,
        unet_dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        num_inference_steps: int = 10,
        action_scale: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        if action_dim <= 0:
            raise ValueError(f"'action_dim' must be positive, got {action_dim}.")
        if obs_cond_dim <= 0:
            raise ValueError(f"'obs_cond_dim' must be positive, got {obs_cond_dim}.")
        if prediction_horizon <= 0:
            raise ValueError(f"'prediction_horizon' must be positive, got {prediction_horizon}.")
        if unet_dim <= 0 or unet_dim % 8 != 0:
            raise ValueError(f"'unet_dim' must be a positive multiple of 8 (the group norm has 8 groups), got {unet_dim}.")
        if len(unet_dim_mults) < 1 or any(m <= 0 for m in unet_dim_mults):
            raise ValueError(f"'unet_dim_mults' must be a non-empty tuple of positive integers, got {unet_dim_mults}.")
        if num_inference_steps <= 0:
            raise ValueError(f"'num_inference_steps' must be positive, got {num_inference_steps}.")

        self.action_dim = int(action_dim)
        self.obs_cond_dim = int(obs_cond_dim)
        self.prediction_horizon = int(prediction_horizon)
        self.num_inference_steps = int(num_inference_steps)

        # Rectified flow interpolates x_t = t*x_1 + (1-t)*x_0 against x_0 ~ N(0, 1), a unit-scale noise prior. The chunk is
        # divided by a fixed per-dimension scale (half the range of each joint) before it meets that prior, and the policy's
        # integration multiplies back by the same scale to return physical units, so every dimension is on the same footing in the loss.
        # It defaults to all-ones only so the net stays constructible in isolation; real callers pass the system's scale, so
        # training and inference use the same normalized space.
        if action_scale is None:
            action_scale_tensor = torch.ones(self.action_dim, dtype=torch.float32)
        else:
            action_scale_tensor = torch.as_tensor(action_scale, dtype=torch.float32).reshape(-1)
            if action_scale_tensor.shape != (self.action_dim,):
                raise ValueError(
                    f"'action_scale' must have shape ({self.action_dim},), got "
                    f"{tuple(action_scale_tensor.shape)}."
                )
            if bool((~torch.isfinite(action_scale_tensor)).any() or (action_scale_tensor <= 0).any()):
                raise ValueError("'action_scale' entries must all be finite and positive.")
        # Non-persistent: it is derived from the config (the system's position scale), not learned, and rebuilt from the
        # checkpoint metadata at both train and eval time rather than loaded with the state dict.
        self.register_buffer("action_scale", action_scale_tensor, persistent=False)

        self._flow_time_distribution = torch.distributions.Beta(torch.tensor(TIME_BETA_ALPHA), torch.tensor(TIME_BETA_BETA))

        self.unet = TemporalUnet(
            horizon=self.prediction_horizon,
            transition_dim=self.action_dim,
            cond_dim=self.obs_cond_dim,
            dim=unet_dim,
            dim_mults=tuple(int(m) for m in unet_dim_mults),
        )

    def reset(self) -> None:
        """Start of a new episode. The network keeps nothing between calls; the call goes on to the U-Net so that a
        stateful layer added anywhere below is reset by it."""
        self.unet.reset()

    def predict_velocity(
        self,
        action_state_flat: torch.Tensor,
        obs_cond: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        chunk = action_state_flat.view(-1, self.prediction_horizon, self.action_dim)
        return self.unet(chunk, timesteps.float(), obs_cond).flatten(1)

    def compute_loss(
        self,
        obs_cond: torch.Tensor,
        actions: torch.Tensor,
        paths: torch.Tensor | None = None,
        *,
        manifold: EmbeddedManifold | None = None,
        anchor_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional flow-matching loss on ``manifold`` (Euclidean space if None).

        Without ``paths`` the chunks ``actions`` (B, H, action_dim) are learned from base samples of the manifold
        (Gaussian noise in Euclidean space) around ``anchor_q`` toward the chunk. With ``paths`` (B, S + 1, H, action_dim),
        the flow is learned along the piecewise linear interpolation of its S + 1 values (SafeFlowMPC Eq. 7). Predicted and
        target velocities are compared in the tangent space at ``x_t``.
        """
        active_manifold = _EUCLIDEAN_MANIFOLD if manifold is None else manifold
        t = sample_flow_time(
            self._flow_time_distribution,
            actions.shape[0],
            actions.device,
            actions.dtype,
            clamp_eps=active_manifold.flow_time_eps,
        )
        scale = self.action_scale.to(device=actions.device, dtype=actions.dtype)
        sample = sample_conditional_path(actions, scale, t, active_manifold, paths=paths, anchor_q=anchor_q)
        pred_velocity = self.predict_velocity(sample.x_t.flatten(1), obs_cond, t)
        pred_velocity = sample.projector(pred_velocity.view_as(sample.x_t)).flatten(1)
        return F.mse_loss(pred_velocity, sample.target_velocity.flatten(1))

    @staticmethod
    def require_one_system(obs_cond: torch.Tensor) -> None:
        if obs_cond.shape[0] != 1:
            raise ValueError(f"The integration serves one system, so the batch must hold one row, got {obs_cond.shape[0]}.")
