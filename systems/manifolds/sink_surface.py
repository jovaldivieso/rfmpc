"""Concave open-top superellipsoid sink surface model."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Mapping

import numpy as np

from systems.config_fields import read_float, read_vector, require_only_known_keys
from systems.configuration_error import ConfigurationError
from .sink_surface_kernel import (
    eval_sink_body_clearance_and_normal,
    eval_sink_equality_constraint_and_jacobian,
    is_sink_kernel_available,
)
from .surface_model import (
    COMMON_SURFACE_KEYS,
    INTERPOLATION_MAX_ROLL_STEP,
    NORM_FLOOR,
    ROLL_SAMPLE_LIMIT,
    SurfaceModel,
    as_constant,
    interpolate_unit_vectors_slerp,
    parallel_transport_tangent,
)

SINK_SURFACE_KEYS = COMMON_SURFACE_KEYS | {"center", "radii", "exponent", "rim_margin"}
SINK_WALL_THICKNESS = 0.03  # [m] ceramic shell thickness for arm body-sphere clearance
DEFAULT_EXPONENT = 4.0
DEFAULT_RIM_MARGIN = 0.04  # [m] the TCP stays this far below the rim
NEWTON_ITERS = 12  # diagonal-Schur KKT iterations for exact superellipsoid closest point
NEWTON_TOL = 1e-13  # step and surface residual tolerance for early exit / active-row masking
NEWTON_MASK_START_ITER = 3  # begin active-row masking once most points have converged
NEWTON_HESSIAN_FLOOR = 1e-2  # lower clamp on diagonal Hessian weight 1 + lam * D
NEWTON_STEP_FLOOR = 1e-12  # guards zero-norm denominators in KKT Newton steps
RIM_BISECTION_ITERS = 18


class SinkSurface(SurfaceModel):
    """Concave open-top superellipsoid basin ``||(p - center) / radii||_p = 1`` for ``z <= center_z``."""

    def __init__(
        self,
        *,
        center: np.ndarray | tuple[float, ...],
        radii: np.ndarray | tuple[float, ...],
        exponent: float,
        rim_margin: float,
        standoff_distance: float,
        surface_tolerance: float,
        max_tilt_angle: float,
        sphere_margin: float,
    ) -> None:
        super().__init__(
            standoff_distance=standoff_distance,
            surface_tolerance=surface_tolerance,
            max_tilt_angle=max_tilt_angle,
            sphere_margin=sphere_margin,
        )
        self.center = np.asarray(center, dtype=float).copy()
        self.radii = np.asarray(radii, dtype=float).copy()
        if np.any(self.radii <= 0.0):
            raise ConfigurationError("'surface.radii' entries must all be positive.")
        self.exponent = float(exponent)
        if self.exponent < 2.0:
            raise ConfigurationError("'surface.exponent' must be >= 2.0.")
        self.rim_margin = float(rim_margin)
        if not 0.0 <= self.rim_margin < float(self.radii[2]):
            raise ConfigurationError("'surface.rim_margin' must satisfy 0 <= rim_margin < radii[2].")
        if self.standoff_distance >= float(np.min(self.radii)):
            raise ConfigurationError("'surface.standoff_distance' must be smaller than min(surface.radii).")

        self._z_max, self._max_newton_step = float(self.center[2] - self.rim_margin), 0.5 * float(np.min(self.radii))
        self._pole, self._u = np.array([0.0, 0.0, 1.0], dtype=float), np.array([1.0, 0.0, 0.0], dtype=float)

    @classmethod
    def config_keys(cls) -> set[str]:
        return set(SINK_SURFACE_KEYS)

    @classmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        require_only_known_keys(raw_surface, cls.config_keys(), context="'surface' config")
        for required in ("center", "radii"):
            if required not in raw_surface:
                raise ConfigurationError(f"'surface.{required}' is required for a sink surface.")
        validated = {
            "type": "sink",
            "center": list(read_vector(raw_surface, "center", 3, ())),
            "radii": list(read_vector(raw_surface, "radii", 3, ())),
            "exponent": read_float(raw_surface, "exponent", DEFAULT_EXPONENT),
            "rim_margin": read_float(raw_surface, "rim_margin", DEFAULT_RIM_MARGIN),
            **SurfaceModel.read_common_fields(raw_surface),
        }
        cls.from_config(validated)  # the constructor checks the values
        return validated

    @classmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> SinkSurface:
        return cls(
            center=surface_config["center"],
            radii=surface_config["radii"],
            exponent=surface_config["exponent"],
            rim_margin=surface_config["rim_margin"],
            standoff_distance=surface_config["standoff_distance"],
            surface_tolerance=surface_config["surface_tolerance"],
            max_tilt_angle=surface_config["max_tilt_angle"],
            sphere_margin=surface_config["sphere_margin"],
        )

    def _ray_norm(self, rel: np.ndarray, radii: np.ndarray, xp: ModuleType = np) -> np.ndarray:
        """``||rel / radii||_p``: the ray from the center along ``rel`` meets the superellipsoid at ``rel / norm``."""
        return (xp.abs(rel / radii) ** self.exponent).sum(-1) ** (1.0 / self.exponent)

    def _gradient_and_curvature(
        self, y: np.ndarray, center: np.ndarray, radii: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``u = (y - center) / radii``, the gradient ``g`` and the diagonal Hessian ``D`` in ``y`` of
        ``f(y) = (sum |u|^p - 1) / p``."""
        u = (y - center) / radii
        if self.exponent == 2.0:
            abs_u_pm2 = xp.ones_like(u)
        elif self.exponent == 4.0:
            abs_u_pm2 = u * u
        else:
            abs_u_pm2 = xp.abs(u) ** (self.exponent - 2.0)
        return u, abs_u_pm2 * u / radii, (self.exponent - 1.0) * abs_u_pm2 / (radii * radii)

    def _ray_initial(
        self, points: np.ndarray, center: np.ndarray, radii: np.ndarray, fallback: np.ndarray, xp: ModuleType = np
    ) -> np.ndarray:
        """Radial projection of ``points`` onto the superellipsoid, ``center + fallback`` at the center."""
        rel = points - center
        rho = self._ray_norm(rel, radii, xp)
        return xp.where((rho > 1e-6)[..., None], center + rel / rho.clip(min=1e-6)[..., None], center + fallback)

    def _closest_point(
        self, points: np.ndarray, center: np.ndarray, radii: np.ndarray, initial: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Closest point ``y`` to ``points`` on ``f(y) = 0`` in any dimension, with ``(y, g, D, lam, ||g||)``.

        Newton on the KKT system ``y - x + lam g(y) = 0``, ``f(y) = 0`` from ``initial``: with ``W = I + lam D``
        diagonal, the Schur complement gives ``d_lam = (f - g^T W^-1 r) / (g^T W^-1 g)`` and
        ``d_y = -W^-1 (r + g d_lam)``; ``W`` is clipped at ``NEWTON_HESSIAN_FLOOR`` and steps at half the smallest
        radius (world frame, meters). Uses ``|u|^p = |u|^(p-2) u^2`` and stops when ``max(||d_y||, |f|) < NEWTON_TOL``
        or at ``NEWTON_ITERS``.
        """
        p = self.exponent
        orig_shape = points.shape
        dim = orig_shape[-1]
        pts_flat = points.reshape(-1, dim)
        y_flat = initial.reshape(-1, dim) + 0.0

        _, g, _ = self._gradient_and_curvature(y_flat, center, radii, xp)
        lam_flat = -((y_flat - pts_flat) * g).sum(-1) / (g * g).sum(-1).clip(min=NEWTON_STEP_FLOOR)

        active: Any = None
        for it in range(NEWTON_ITERS):
            if active is None:
                y_a, pts_a, lam_a = y_flat, pts_flat, lam_flat
            else:
                y_a, pts_a, lam_a = y_flat[active], pts_flat[active], lam_flat[active]
            _, g, D = self._gradient_and_curvature(y_a, center, radii, xp)
            f_val = ((g * (y_a - center)).sum(-1) - 1.0) / p
            inv_w = 1.0 / (1.0 + lam_a[..., None] * D).clip(min=NEWTON_HESSIAN_FLOOR)
            r_y = (y_a - pts_a) + lam_a[..., None] * g
            gw = g * inv_w
            d_lam = (f_val - (gw * r_y).sum(-1)) / (g * gw).sum(-1).clip(min=NEWTON_STEP_FLOOR)
            d_y = -(r_y + g * d_lam[..., None]) * inv_w

            raw_step_norm = xp.sqrt((d_y * d_y).sum(-1))
            scale = (self._max_newton_step / raw_step_norm.clip(min=NEWTON_STEP_FLOOR)).clip(max=1.0)
            y_new = y_a + d_y * scale[..., None]
            lam_new = lam_a + d_lam * scale
            if active is None:
                y_flat, lam_flat = y_new, lam_new
            else:
                y_flat[active] = y_new
                lam_flat[active] = lam_new

            still = (raw_step_norm >= NEWTON_TOL) | (xp.abs(f_val) >= NEWTON_TOL)
            if not bool(still.any()):
                break
            if it >= NEWTON_MASK_START_ITER:
                if active is None:
                    if int(still.sum()) * 2 < len(pts_flat):
                        active = xp.where(still)[0]
                else:
                    active = active[still]

        y = y_flat.reshape(orig_shape)
        _, g, D = self._gradient_and_curvature(y, center, radii, xp)
        g_norm_sq = (g * g).sum(-1).clip(min=NEWTON_STEP_FLOOR)
        lam = -((y - points) * g).sum(-1) / g_norm_sq
        return y, g, D, lam, xp.sqrt(g_norm_sq)

    def _closest_basin_point(
        self, points: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        center = as_constant(self.center, points, xp)
        radii = as_constant(self.radii, points, xp)
        floor = as_constant([0.0, 0.0, -float(self.radii[2])], points, xp)
        radial = self._ray_initial(points, center, radii, floor, xp)
        axis = self._axis_initial(points, center, radii, xp)
        inside = self._ray_norm(points - center, radii, xp) < 1.0
        axis_nearer = ((axis - points) ** 2).sum(-1) < ((radial - points) ** 2).sum(-1)
        initial = xp.where((inside & axis_nearer)[..., None], axis, radial)
        return self._closest_point(points, center, radii, initial, xp)

    def _axis_initial(self, points: np.ndarray, center: np.ndarray, radii: np.ndarray, xp: ModuleType = np) -> np.ndarray:
        """Nearest of the six hits of the superellipsoid along ``+-e_i`` from interior ``points``: the radial projection
        of a point deep in an elongated basin starts Newton in the basin of a farther wall."""
        u = (points - center) / radii
        powers = xp.abs(u) ** self.exponent
        reach = (1.0 - (powers.sum(-1)[..., None] - powers)).clip(min=0.0) ** (1.0 / self.exponent)
        gaps_up, gaps_down = radii * (reach - u), radii * (reach + u)
        # downward gaps first: argmin breaks a tie at z = center_z toward the floor, not the open top
        nearest = xp.concat([gaps_down, gaps_up], -1).argmin(-1)[..., None] == as_constant(np.arange(6.0), points, xp)
        return points - nearest[..., :3] * gaps_down + nearest[..., 3:] * gaps_up

    def compute_signed_distance_and_normal(self, points: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray]:
        y, g, _, _, g_norm = self._closest_basin_point(points, xp)
        normals = -g / g_norm[..., None]
        distances = ((points - y) * normals).sum(-1)
        return distances, normals

    def compute_signed_distance_normal_and_shape(
        self, points: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed distance, inward unit normal ``n = -g / ||g||``, and exact shape operator ``S = dn/dx`` [1/m].

        Formula (Implicit Function Theorem on the closest-point KKT system ``y - x + lam g(y) = 0, f(y) = 0``;
        own derivation): with ``W = I + lam D`` (``D = diag(nabla^2 f(y))``):
            dy/dx = W^-1 - (W^-1 g)(W^-1 g)^T / (g^T W^-1 g)
            dn/dy = -(I - n n^T) D / ||g||
            S     = dn/dx = (dn/dy) (dy/dx).

        Shapes (world frame, meters): ``points (..., 3) -> (distances (...), normals (..., 3), shape (..., 3, 3))``.
        """
        y, g, D, lam, g_norm = self._closest_basin_point(points, xp)
        normals = -g / g_norm[..., None]
        distances = ((points - y) * normals).sum(-1)

        inv_w = 1.0 / (1.0 + lam[..., None] * D).clip(min=NEWTON_HESSIAN_FLOOR)
        gw = g * inv_w
        denom = (g * gw).sum(-1).clip(min=NEWTON_STEP_FLOOR)
        eye = xp.eye(3, dtype=points.dtype, device=points.device)
        dy_dx = inv_w[..., :, None] * eye - (gw[..., :, None] * gw[..., None, :]) / denom[..., None, None]
        dn_dy = -(eye - normals[..., :, None] * normals[..., None, :]) * (D / g_norm[..., None])[..., None, :]
        shape = xp.einsum("...ij,...jk->...ik", dn_dy, dy_dx)
        return distances, normals, shape

    def _closest_rim_point(self, points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest point ``y_xy`` and outward 2-D unit normal on the rim superellipse ``z = center_z``."""
        c_xy, r_xy = self.center[:2], self.radii[:2]
        initial = self._ray_initial(points_xy, c_xy, r_xy, np.array([r_xy[0], 0.0]))
        y, g, _, _, g_norm = self._closest_point(points_xy, c_xy, r_xy, initial)
        return y, g / g_norm[..., None]

    def _nearest_floor_point(self, points: np.ndarray) -> np.ndarray:
        """Nearest basin point to ``points`` (N, 3) above the opening: the Newton closest point started at the floor
        below them when it lies on the basin and is nearer, otherwise that floor point."""
        u_xy = (points[:, :2] - self.center[:2]) / self.radii[:2]
        depth = np.maximum(1.0 - (np.abs(u_xy) ** self.exponent).sum(-1), 0.0) ** (1.0 / self.exponent)
        below = points.copy()
        below[:, 2] = self.center[2] - self.radii[2] * depth
        y, *_ = self._closest_point(points, self.center, self.radii, below)
        on_basin = (y[:, 2] <= self.center[2]) & (np.abs(self._ray_norm(y - self.center, self.radii) - 1.0) < 1e-6)
        nearer = on_basin & (np.linalg.norm(points - y, axis=-1) < np.linalg.norm(points - below, axis=-1))
        return np.where(nearer[:, None], y, below)

    @property
    def prefers_numpy_cpu(self) -> bool:
        return is_sink_kernel_available()

    def compute_equality_constraint_and_jacobian(
        self, tcp_positions: np.ndarray, tcp_rotations: np.ndarray, tcp_pos_jacobians: np.ndarray,
        tcp_z_jacobians: np.ndarray, xp: ModuleType = np,
    ) -> tuple[np.ndarray, np.ndarray]:
        if xp is np:
            res = eval_sink_equality_constraint_and_jacobian(
                tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians,
                self.center, self.radii, self.exponent, self.standoff_distance,
            )
            if res is not None:
                return res
        return super().compute_equality_constraint_and_jacobian(
            tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians, xp=xp
        )

    def compute_body_clearance_and_normal(
        self, sphere_centers: np.ndarray, *, cutoff_distance: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Signed clearance and outward push normal from the open-top ceramic sink shell of thickness ``SINK_WALL_THICKNESS``."""
        kernel_res = eval_sink_body_clearance_and_normal(
            sphere_centers, self.center, self.radii, self.exponent, SINK_WALL_THICKNESS,
            cutoff_distance=cutoff_distance,
        )
        if kernel_res is not None:
            return kernel_res
        pts = np.asarray(sphere_centers, dtype=float)
        if cutoff_distance is not None:
            half_ext = self.radii + SINK_WALL_THICKNESS
            aabb_lo = self.center - half_ext
            aabb_hi = np.array([self.center[0] + half_ext[0], self.center[1] + half_ext[1], self.center[2]], dtype=float)
            delta = np.maximum(pts - aabb_hi, 0.0) - np.maximum(aabb_lo - pts, 0.0)
            d_aabb = np.linalg.norm(delta, axis=-1)
            cutoff = np.broadcast_to(np.asarray(cutoff_distance, dtype=float), pts.shape[:-1])
            near = d_aabb <= cutoff
            clearance = d_aabb.copy()
            normal = delta / np.maximum(d_aabb, 1e-12)[..., None]
            if np.any(near):
                c_near, n_near = self.compute_body_clearance_and_normal(pts[near])
                clearance[near] = c_near
                normal[near] = n_near
            return clearance, normal

        above_rim = pts[..., 2] > self.center[2]
        below_rim = ~above_rim
        clearance = np.empty(pts.shape[:-1], dtype=float)
        normal = np.empty_like(pts)

        if np.any(below_rim):
            d_in, n_in = self.compute_signed_distance_and_normal(pts[below_rim])
            # Below the rim: inner cavity (d_in >= 0), inner and outer half of the wall, exterior (d_out > thickness).
            d_out = -d_in
            on_outer_side = d_out > 0.5 * SINK_WALL_THICKNESS
            clearance[below_rim] = np.where(on_outer_side, d_out - SINK_WALL_THICKNESS, d_in)
            normal[below_rim] = np.where(on_outer_side[..., None], -n_in, n_in)

        if not np.any(above_rim):
            return clearance, normal

        # Above the rim: the flat rim annulus at z = center_z or, over the opening, the basin below.
        above = pts[above_rim]
        y_rim_xy, e_out_xy = self._closest_rim_point(above[:, :2])
        s_xy = np.sum((above[:, :2] - y_rim_xy) * e_out_xy, axis=-1)
        y_rim = np.empty_like(above)
        y_rim[:, :2] = y_rim_xy + np.clip(s_xy, 0.0, SINK_WALL_THICKNESS)[:, None] * e_out_xy
        y_rim[:, 2] = self.center[2]
        nearest = y_rim
        over_opening = s_xy < 0.0
        if np.any(over_opening):
            y_floor = self._nearest_floor_point(above[over_opening])
            floor_nearer = np.linalg.norm(above[over_opening] - y_floor, axis=-1) < np.linalg.norm(
                above[over_opening] - y_rim[over_opening], axis=-1
            )
            nearest[over_opening] = np.where(floor_nearer[:, None], y_floor, y_rim[over_opening])
        diff = above - nearest
        distance = np.linalg.norm(diff, axis=-1)
        clearance[above_rim] = distance
        normal[above_rim] = diff / np.maximum(distance, 1e-12)[:, None]
        return clearance, normal

    def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return np.asarray(points, dtype=float)[..., 2] <= self._z_max + margin

    @property
    def num_lateral_constraints(self) -> int:
        return 1

    def linearize_lateral_constraints(
        self,
        tcp_positions: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        q_traj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_z = np.asarray(tcp_pos_jacobians, dtype=float)[:, 2, :]
        ub_z = self._z_max + np.einsum("hn,hn->h", a_z, q_traj) - np.asarray(tcp_positions, dtype=float)[:, 2]
        lb_z = np.full((len(q_traj), 1), -np.inf)
        return a_z[:, None, :], lb_z, ub_z[:, None]

    def surface_point_and_normal(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Point ``(..., 3)`` where the ray from ``center`` along ``directions`` meets the basin, and the inward unit
        normal there."""
        d = np.asarray(directions, dtype=float)
        y = self.center + d / np.maximum(self._ray_norm(d, self.radii), NORM_FLOOR)[..., None]
        _, g, _ = self._gradient_and_curvature(y, self.center, self.radii)
        return y, -g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), NORM_FLOOR)

    def standoff_point_and_normal(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Standoff TCP position ``y + standoff * n`` and inward unit normal ``n`` along the rays ``directions``."""
        y, n = self.surface_point_and_normal(directions)
        return y + self.standoff_distance * n, n

    def _parallel_tangent_basis(self, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Singularity-free parallel-transport tangent vectors ``(t1, t2)`` from ``+e_z`` across the sink interior."""
        n = np.asarray(normal, dtype=float)
        t1 = parallel_transport_tangent(n, self._pole, self._u)
        t1 = t1 / max(float(np.linalg.norm(t1)), NORM_FLOOR)
        t2 = np.cross(-n, t1)
        t2 = t2 / max(float(np.linalg.norm(t2)), NORM_FLOOR)
        return t1, t2

    def _rotation_for_normal_and_roll(self, normal: np.ndarray, roll: float) -> np.ndarray:
        t1, t2 = self._parallel_tangent_basis(normal)
        z = -normal
        x = np.cos(roll) * t1 + np.sin(roll) * t2
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def _roll_of_rotation(self, normal: np.ndarray, rotation: np.ndarray) -> float:
        t1, t2 = self._parallel_tangent_basis(normal)
        x_axis = np.asarray(rotation, dtype=float)[:, 0]
        return float(np.arctan2(np.dot(t2, x_axis), np.dot(t1, x_axis)))

    def clamp_direction_to_rim(self, direction: np.ndarray) -> np.ndarray:
        """Tilt a lower-hemisphere ``direction`` deeper into the bowl until its standoff point is below ``z_max``."""
        v = np.asarray(direction, dtype=float).copy()
        if v[2] > -1e-4:
            v[2] = -1e-4
        v /= max(float(np.linalg.norm(v)), 1e-12)
        pos, _ = self.standoff_point_and_normal(v)
        if pos[2] <= self._z_max:
            return v
        horiz = np.array([v[0], v[1], 0.0], dtype=float)
        h_norm = float(np.linalg.norm(horiz))
        if h_norm <= 1e-12:
            return np.array([0.0, 0.0, -1.0], dtype=float)
        horiz /= h_norm
        lo, hi = 0.0, 0.5 * np.pi
        for _ in range(RIM_BISECTION_ITERS):
            mid = 0.5 * (lo + hi)
            cand = np.cos(mid) * horiz + np.array([0.0, 0.0, -np.sin(mid)])
            cand_pos, _ = self.standoff_point_and_normal(cand)
            if cand_pos[2] > self._z_max:
                lo = mid
            else:
                hi = mid
        return np.cos(hi) * horiz + np.array([0.0, 0.0, -np.sin(hi)])

    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        z_margin = min(0.015, 0.25 * self.rim_margin) if self.rim_margin > 0.0 else 0.005
        z_limit = self._z_max - z_margin
        for _ in range(256):
            cos_theta = float(rng.uniform(0.02, 1.0))
            sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            direction = np.array([sin_theta * np.cos(phi), sin_theta * np.sin(phi), -cos_theta], dtype=float)
            pos, n = self.standoff_point_and_normal(direction)
            if pos[2] <= z_limit:
                roll = float(rng.uniform(-ROLL_SAMPLE_LIMIT, ROLL_SAMPLE_LIMIT))
                return pos, self._rotation_for_normal_and_roll(n, roll)
        pos, n = self.standoff_point_and_normal(np.array([0.0, 0.0, -1.0], dtype=float))
        roll = float(rng.uniform(-ROLL_SAMPLE_LIMIT, ROLL_SAMPLE_LIMIT))
        return pos, self._rotation_for_normal_and_roll(n, roll)

    def interpolate_poses(
        self,
        start_pos: np.ndarray,
        start_rot: np.ndarray,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        spacing: float = 0.03,
    ) -> tuple[np.ndarray, np.ndarray]:
        endpoints = np.stack([np.asarray(start_pos, dtype=float), np.asarray(goal_pos, dtype=float)])
        y_end, *_ = self._closest_basin_point(endpoints)
        v_raw = (y_end - self.center[None, :]) / self.radii[None, :]
        v_raw /= np.maximum(np.linalg.norm(v_raw, axis=-1, keepdims=True), 1e-12)
        v0 = self.clamp_direction_to_rim(v_raw[0] * self.radii)
        v1 = self.clamp_direction_to_rim(v_raw[1] * self.radii)

        _, n0 = self.standoff_point_and_normal(v0)
        _, n1 = self.standoff_point_and_normal(v1)
        psi0 = self._roll_of_rotation(n0, start_rot)
        psi1 = self._roll_of_rotation(n1, goal_rot)
        dpsi = float((psi1 - psi0 + np.pi) % (2.0 * np.pi) - np.pi)

        u0 = v0 / self.radii
        u0 /= max(float(np.linalg.norm(u0)), 1e-12)
        u1 = v1 / self.radii
        u1 /= max(float(np.linalg.norm(u1)), 1e-12)
        omega = float(np.arccos(np.clip(np.dot(u0, u1), -1.0, 1.0)))
        arc_est = 1.3 * float(np.max(self.radii)) * omega
        steps = max(2, int(np.ceil(max(arc_est / spacing, abs(dpsi) / INTERPOLATION_MAX_ROLL_STEP))) + 1)
        alphas = np.linspace(0.0, 1.0, steps)
        # Opposite walls near the rim: sweep through the sink floor (0, 0, -1).
        dirs = interpolate_unit_vectors_slerp(u0, u1, alphas, np.array([0.0, 0.0, -1.0], dtype=float))

        positions = np.empty((steps, 3), dtype=float)
        rotations = np.empty((steps, 3, 3), dtype=float)
        psis = psi0 + alphas * dpsi
        for i in range(steps):
            ray = self.clamp_direction_to_rim(dirs[i] * self.radii)
            pos_i, n_i = self.standoff_point_and_normal(ray)
            positions[i] = pos_i
            rotations[i] = self._rotation_for_normal_and_roll(n_i, float(psis[i]))
        return positions, rotations

    def build_mesh_spec(self) -> dict[str, Any]:
        return {
            "type": "sink", "center": self.center.copy(), "radii": self.radii.copy(),
            "exponent": self.exponent, "rim_margin": self.rim_margin, "standoff_distance": self.standoff_distance,
            "wall_thickness": SINK_WALL_THICKNESS, "surface_point_and_normal": self.surface_point_and_normal,
        }
