from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from learning.models.embedded_manifold import EmbeddedManifold
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.temporal_unet import TemporalUnet

_EUCLIDEAN_MANIFOLD = EuclideanManifold()


TIME_BETA_ALPHA = 1.5
TIME_BETA_BETA = 1.0


def sample_flow_time(
    distribution: torch.distributions.Distribution,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample rectified flow times ``t = 1 - Beta(1.5, 1)`` in ``[0, 1]`` on CPU and block-transfer to ``device``."""
    # Sampled on the CPU because the Dirichlet sampler behind Beta is not implemented on MPS; the copy must
    # block (never non_blocking=True) so temporary host memory is not freed before transfer completes.
    return 1.0 - distribution.sample(shape).to(device=device, dtype=dtype)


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
        conditional_knots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional flow-matching loss along discrete geodesics on ``manifold`` (Euclidean space if None).

        Geodesic knots come from ``conditional_knots (B, K + 1, H, action_dim)`` when given, else from
        ``paths (B, S + 1, H, action_dim)`` via ``geodesic_knots_along_path``, else from base samples around
        ``anchor_q`` toward ``actions``. At a fresh flow time ``t ~ 1 - Beta(1.5, 1)``, the predicted velocity in
        ``T_{x_t} M`` is regressed against the geodesic velocity in ``T_{x_t}^{cone} M``.
        """
        active_manifold = _EUCLIDEAN_MANIFOLD if manifold is None else manifold
        scale = self.action_scale.to(device=actions.device, dtype=actions.dtype)
        t = sample_flow_time(self._flow_time_distribution, (actions.shape[0], 1), actions.device, actions.dtype)[:, 0]
        if conditional_knots is not None:
            knots = conditional_knots
        elif paths is not None:
            knots = active_manifold.geodesic_knots_along_path(paths / scale, scale)
        else:
            q_anchor = actions[:, 0, :] if anchor_q is None else anchor_q
            x_0 = active_manifold.sample_base((q_anchor / scale).unsqueeze(1).expand_as(actions), scale)
            x_1 = active_manifold.project(actions / scale, scale)
            knots = active_manifold.geodesic_knots(x_0, x_1, scale)
        x_t, target_velocity, projector = active_manifold.evaluate_geodesic(knots, t, scale)
        pred_velocity = self.predict_velocity(x_t.flatten(1), obs_cond, t)
        pred_velocity = projector(pred_velocity.view_as(x_t)).flatten(1)
        return F.mse_loss(pred_velocity, target_velocity.flatten(1))

    @staticmethod
    def require_one_system(obs_cond: torch.Tensor) -> None:
        if obs_cond.shape[0] != 1:
            raise ValueError(f"The integration serves one system, so the batch must hold one row, got {obs_cond.shape[0]}.")
