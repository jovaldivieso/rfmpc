from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from learning.manifolds.embedded_manifold import EmbeddedManifold, GeodesicTargetBatch
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.flow.temporal_unet import TemporalUnet

TIME_BETA_ALPHA = 1.5
TIME_BETA_BETA = 1.0


class FlowVelocityNet(nn.Module):
    """Conditional flow-matching velocity-prediction network: given a noisy chunk of positions, a conditioning vector,
    and a scalar flow time ``t in [0, 1]``, predicts the denoising velocity trained via conditional flow matching
    (``compute_loss``).

    The network is SafeFlowMPC's temporal U-Net (``TemporalUnet``), conditioned on the flat ``obs_cond`` vector and on
    ``t``. The horizon must be divisible by ``2 ** (len(unet_dim_mults) - 1)``.
    """

    def __init__(
        self,
        position_dim: int,
        obs_cond_dim: int,
        prediction_horizon: int = 16,
        unet_dim: int = 32,
        unet_dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        num_inference_steps: int = 10,
        position_scale: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        if position_dim <= 0:
            raise ValueError(f"'position_dim' must be positive, got {position_dim}.")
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

        self.position_dim = int(position_dim)
        self.obs_cond_dim = int(obs_cond_dim)
        self.prediction_horizon = int(prediction_horizon)
        self.unet_dim = int(unet_dim)
        self.unet_dim_mults = tuple(int(m) for m in unet_dim_mults)
        self.num_inference_steps = int(num_inference_steps)

        if position_scale is None:
            position_scale_tensor = torch.ones(self.position_dim, dtype=torch.float32)
        else:
            position_scale_tensor = torch.as_tensor(position_scale, dtype=torch.float32).reshape(-1)
            if position_scale_tensor.shape != (self.position_dim,):
                raise ValueError(
                    f"'position_scale' must have shape ({self.position_dim},), got "
                    f"{tuple(position_scale_tensor.shape)}."
                )
            if bool((~torch.isfinite(position_scale_tensor)).any() or (position_scale_tensor <= 0).any()):
                raise ValueError("'position_scale' entries must all be finite and positive.")
        # Non-persistent: derived from the system's position range and rebuilt from checkpoint metadata rather than
        # loaded with the network weights so all flow variants share identical state dict keys.
        self.register_buffer("position_scale", position_scale_tensor, persistent=False)
        # Held on CPU because the Dirichlet sampler behind Beta is not implemented on MPS.
        self.time_distribution = torch.distributions.Beta(
            torch.tensor(TIME_BETA_ALPHA), torch.tensor(TIME_BETA_BETA)
        )

        self.unet = TemporalUnet(
            horizon=self.prediction_horizon,
            transition_dim=self.position_dim,
            cond_dim=self.obs_cond_dim,
            dim=self.unet_dim,
            dim_mults=self.unet_dim_mults,
        )

    def sample_training_time(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Sample ``t ~ 1 - Beta(1.5, 1)`` on CPU and copy synchronously to ``(device, dtype)``."""
        # Synchronous host-to-device copy ensures temporary CPU storage outlives the transfer on MPS.
        return 1.0 - self.time_distribution.sample((batch_size,)).to(device=device, dtype=dtype)

    def reset(self) -> None:
        """Start of a new episode; forwards reset to the underlying ``TemporalUnet``."""
        self.unet.reset()

    def predict_velocity(
        self,
        positions_flat: torch.Tensor,
        obs_cond: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Predict flattened velocity field ``u_theta(x_t, obs_cond, t)`` for flattened normalized positions."""
        chunk = positions_flat.view(-1, self.prediction_horizon, self.position_dim)
        return self.unet(chunk, timesteps.float(), obs_cond).flatten(1)

    def forward(
        self,
        positions_flat: torch.Tensor,
        obs_cond: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        return self.predict_velocity(positions_flat, obs_cond, timesteps)

    def compute_loss_from_target(
        self,
        obs_cond: torch.Tensor,
        t: torch.Tensor,
        target: GeodesicTargetBatch,
        *,
        manifold: EmbeddedManifold | None = None,
    ) -> torch.Tensor:
        """Forward velocity network on MPS/GPU and evaluate manifold-projected MSE against ``target``."""
        active_manifold: EmbeddedManifold = EuclideanManifold() if manifold is None else manifold
        device, dtype = obs_cond.device, obs_cond.dtype
        t_dev = t.to(device=device, dtype=dtype)
        tgt_dev = target.to(device=device, dtype=dtype)
        pred_velocity = self.predict_velocity(tgt_dev.x_t.flatten(1), obs_cond, t_dev).view_as(tgt_dev.x_t)
        return active_manifold.compute_loss_from_target(pred_velocity, tgt_dev)

    def compute_loss(
        self,
        obs_cond: torch.Tensor,
        positions: torch.Tensor,
        paths: torch.Tensor | None = None,
        *,
        manifold: EmbeddedManifold | None = None,
        anchor_q: torch.Tensor | None = None,
        conditional_knots: torch.Tensor | None = None,
        path_slopes: torch.Tensor | None = None,
        conditional_slopes: torch.Tensor | None = None,
        precomputed_t: torch.Tensor | None = None,
        precomputed_target: GeodesicTargetBatch | None = None,
    ) -> torch.Tensor:
        """Conditional flow-matching MSE loss along discrete geodesics on ``manifold`` (Chen & Lipman, Eq. 9-10).

        Geodesic knots come from ``conditional_knots (B, K + 1, H, position_dim)`` when given, else from
        precomputed safe path knots ``paths (B, S + 1, H, position_dim)``, else from base samples around
        ``anchor_q`` toward ``positions``. At flow time ``t ~ 1 - Beta(1.5, 1)``, evaluates the path on
        ``manifold`` (retracting off-manifold safety projections back onto ``M`` when needed), projects the predicted
        velocity onto ``T_{x_t} M``, and regresses against the conditional tangent velocity in ``T_{x_t}^{cone} M``.
        When ``precomputed_t`` and ``precomputed_target`` are passed from a ``DataLoader`` worker, skips target
        construction on the main thread.
        """
        active_manifold: EmbeddedManifold = EuclideanManifold() if manifold is None else manifold
        if precomputed_t is not None and precomputed_target is not None:
            return self.compute_loss_from_target(
                obs_cond, precomputed_t, precomputed_target, manifold=active_manifold
            )
        scale = self.position_scale.to(device=positions.device, dtype=positions.dtype)
        t = self.sample_training_time(positions.shape[0], positions.device, positions.dtype)
        knot_slopes: torch.Tensor | None = None
        if conditional_knots is not None:
            knots = conditional_knots.to(device=positions.device) if positions.device.type != "mps" else conditional_knots
            if conditional_slopes is not None:
                knot_slopes = (
                    conditional_slopes.to(device=positions.device) if positions.device.type != "mps" else conditional_slopes
                )
        elif paths is not None:
            knots, knot_slopes = active_manifold.prepare_path_knots_and_slopes(
                paths, path_slopes, scale, positions.device, positions.dtype
            )
        else:
            q_anchor = positions[:, 0, :] if anchor_q is None else anchor_q
            x_0 = active_manifold.sample_base((q_anchor / scale).unsqueeze(1).expand_as(positions), scale)
            x_1 = active_manifold.project(positions / scale, scale)
            knots = active_manifold.compute_geodesic_knots(x_0, x_1, scale)
        target = active_manifold.evaluate_geodesic_target(knots, t, scale, knot_slopes=knot_slopes)
        return self.compute_loss_from_target(obs_cond, t, target, manifold=active_manifold)

    @staticmethod
    def require_one_system(obs_cond: torch.Tensor) -> None:
        if obs_cond.shape[0] != 1:
            raise ValueError(f"The integration serves one system, so the batch must hold one row, got {obs_cond.shape[0]}.")
