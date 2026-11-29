"""Sphere and spherical-cap surface model."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Mapping

import numpy as np

from systems.config_fields import read_float, read_vector, require_only_known_keys
from systems.configuration_error import ConfigurationError
from .surface_model import (
    COMMON_SURFACE_KEYS,
    INTERPOLATION_MAX_ROLL_STEP,
    NORM_FLOOR,
    RADIUS_FLOOR,
    ROLL_SAMPLE_LIMIT,
    SurfaceModel,
    as_constant,
    interpolate_unit_vectors_slerp,
    parallel_transport_tangent,
)

SPHERE_SURFACE_KEYS = COMMON_SURFACE_KEYS | {"center", "radius", "cap_axis", "max_polar_angle"}


class SphereSurface(SurfaceModel):
    """Sphere (or spherical cap when ``max_polar_angle`` is given) centered at ``center`` with ``radius``."""

    def __init__(
        self,
        *,
        center: np.ndarray | tuple[float, ...],
        radius: float,
        cap_axis: np.ndarray | tuple[float, ...] | None = None,
        max_polar_angle: float | None = None,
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
        self.radius = float(radius)
        if self.radius <= 0:
            raise ConfigurationError("'surface.radius' must be positive.")
        if cap_axis is None:
            raw_axis = np.array([-self.center[0], -self.center[1], 0.60 - self.center[2]], dtype=float)
            raw_norm = float(np.linalg.norm(raw_axis))
            self.cap_axis = raw_axis / raw_norm if raw_norm > 1e-12 else np.array([-1.0, 0.0, 0.0], dtype=float)
        else:
            axis_arr = np.asarray(cap_axis, dtype=float)
            axis_norm = float(np.linalg.norm(axis_arr))
            if axis_norm <= 1e-12:
                raise ConfigurationError("'surface.cap_axis' must be non-zero.")
            self.cap_axis = axis_arr / axis_norm
        if max_polar_angle is None:
            self.max_polar_angle: float | None = None
        else:
            self.max_polar_angle = float(max_polar_angle)
            if not 0 < self.max_polar_angle <= 0.5 * np.pi:
                raise ConfigurationError("'surface.max_polar_angle' must be in (0, pi/2].")

        helper = np.array([1.0, 0.0, 0.0]) if abs(self.cap_axis[2]) >= 0.9 else np.array([0.0, 0.0, 1.0])
        self.u = np.cross(helper, self.cap_axis)
        self.u = self.u / np.linalg.norm(self.u)
        self.v = np.cross(self.cap_axis, self.u)

    @classmethod
    def config_keys(cls) -> set[str]:
        return set(SPHERE_SURFACE_KEYS)

    @classmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        require_only_known_keys(raw_surface, cls.config_keys(), context="'surface' config")
        for required in ("center", "radius"):
            if required not in raw_surface:
                raise ConfigurationError(f"'surface.{required}' is required for a sphere surface.")
        center = read_vector(raw_surface, "center", 3, ())
        radius = read_float(raw_surface, "radius", 0.0)
        if radius <= 0:
            raise ConfigurationError("'surface.radius' must be positive.")
        cap_axis: list[float] | None = None
        if raw_surface.get("cap_axis") is not None:
            axis_raw = np.array(read_vector(raw_surface, "cap_axis", 3, ()), dtype=float)
            axis_norm = float(np.linalg.norm(axis_raw))
            if axis_norm <= 1e-12:
                raise ConfigurationError("'surface.cap_axis' must have non-zero norm.")
            cap_axis = (axis_raw / axis_norm).tolist()
        max_polar_angle: float | None = None
        if raw_surface.get("max_polar_angle") is not None:
            max_polar_angle = read_float(raw_surface, "max_polar_angle", 0.0)
            if not 0 < max_polar_angle <= 0.5 * np.pi:
                raise ConfigurationError("'surface.max_polar_angle' must be in (0, pi/2].")
        return {
            "type": "sphere",
            "center": list(center),
            "radius": radius,
            "cap_axis": cap_axis,
            "max_polar_angle": max_polar_angle,
            **SurfaceModel.read_common_fields(raw_surface),
        }

    @classmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> SphereSurface:
        return cls(
            center=surface_config["center"],
            radius=surface_config["radius"],
            cap_axis=surface_config.get("cap_axis"),
            max_polar_angle=surface_config.get("max_polar_angle"),
            standoff_distance=surface_config["standoff_distance"],
            surface_tolerance=surface_config["surface_tolerance"],
            max_tilt_angle=surface_config["max_tilt_angle"],
            sphere_margin=surface_config["sphere_margin"],
        )

    def _parallel_tangent_basis(self, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Singularity-free parallel-transport tangent vectors ``(t_1, t_2)`` from ``cap_axis`` across the cap.

        Formula (stereographic parallel transport on ``S^2``):
            t_w(n) = normalize(w - ((n . w) / (1 + n . a_cap)) (a_cap + n)),   w in {u, v}.
        """
        n = np.asarray(normals, dtype=float)
        t1 = parallel_transport_tangent(n, self.cap_axis, self.u)
        t2 = parallel_transport_tangent(n, self.cap_axis, self.v)
        t1 = t1 / np.maximum(np.linalg.norm(t1, axis=-1, keepdims=True), NORM_FLOOR)
        t2 = t2 / np.maximum(np.linalg.norm(t2, axis=-1, keepdims=True), NORM_FLOOR)
        return t1, t2

    def compute_signed_distance_and_normal(self, points: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance ``d(p) = ||p - c||_2 - R`` and outward unit normal ``n(p) = (p - c) / ||p - c||_2``."""
        rel = points - as_constant(self.center, points, xp)
        r = xp.sqrt((rel * rel).sum(-1)).clip(min=RADIUS_FLOOR)
        normals = rel / r[..., None]
        return r - self.radius, normals

    def compute_signed_distance_normal_and_shape(
        self, points: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed distance ``d``, unit normal ``n``, and spherical shape operator ``S = dn/dp = (I - n n^T) / ||p - c||_2``."""
        distances, normals = self.compute_signed_distance_and_normal(points, xp)
        r = distances + self.radius
        eye = xp.eye(3, dtype=points.dtype, device=points.device)
        shape = (eye - normals[..., :, None] * normals[..., None, :]) / r[..., None, None]
        return distances, normals, shape

    def _chart_pole_and_basis(self, normals: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cap_axis = as_constant(self.cap_axis, normals, xp)
        return (
            xp.where(((normals @ cap_axis) >= 0.0)[..., None], cap_axis, -cap_axis),
            xp.broadcast_to(as_constant(self.u, normals, xp), normals.shape),
            xp.broadcast_to(as_constant(self.v, normals, xp), normals.shape),
        )

    def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        if self.max_polar_angle is None:
            return np.ones(np.asarray(points, dtype=float).shape[:-1], dtype=bool)
        _, normals = self.compute_signed_distance_and_normal(points)
        r_tcp = self.radius + self.standoff_distance
        ang = min(np.pi, self.max_polar_angle + margin / r_tcp)
        return (normals @ self.cap_axis) >= np.cos(ang)

    @property
    def num_lateral_constraints(self) -> int:
        return 0 if self.max_polar_angle is None else 1

    def linearize_lateral_constraints(
        self,
        tcp_positions: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        q_traj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First-order linearization of the cap-angle bound ``c(p) = r_tcp (n(p) . a_cap - cos(theta_max)) >= 0``.

        Scaling by ``r_tcp = R + d_standoff`` puts ``c(p)`` in meters so slacks compare with obstacle clearances;
        gradient ``dc/dp = (r_tcp / r) (a_cap - (n . a_cap) n)``. Shapes: ``(H, 1, n), (H, 1), (H, 1)``.
        """
        if self.max_polar_angle is None:
            return (
                np.empty((len(q_traj), 0, q_traj.shape[1]), dtype=float),
                np.empty((len(q_traj), 0), dtype=float),
                np.empty((len(q_traj), 0), dtype=float),
            )
        rel = np.asarray(tcp_positions, dtype=float) - self.center
        r = np.maximum(np.linalg.norm(rel, axis=-1), RADIUS_FLOOR)
        n = rel / r[:, None]
        r_tcp = self.radius + self.standoff_distance
        na = n @ self.cap_axis
        c_val = r_tcp * (na - np.cos(self.max_polar_angle))
        grad_p = (r_tcp / r[:, None]) * (self.cap_axis[None, :] - na[:, None] * n)
        a_cap = np.einsum("hc,hcn->hn", grad_p, tcp_pos_jacobians)
        lb_cap = np.einsum("hn,hn->h", a_cap, q_traj) - c_val
        ub_cap = np.full((len(q_traj), 1), np.inf)
        return a_cap[:, None, :], lb_cap[:, None], ub_cap

    def _rotation_for_normal_and_roll(self, normal: np.ndarray, roll: float) -> np.ndarray:
        t1, t2 = self._parallel_tangent_basis(normal)
        z = -normal
        x0, y0 = t2, t1
        x = np.cos(roll) * x0 + np.sin(roll) * y0
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def _roll_of_rotation(self, normal: np.ndarray, rotation: np.ndarray) -> float:
        t1, t2 = self._parallel_tangent_basis(normal)
        x_axis = np.asarray(rotation, dtype=float)[:, 0]
        return float(np.arctan2(np.dot(t1, x_axis), np.dot(t2, x_axis)))

    def _clamp_normal_to_cap(self, normal: np.ndarray) -> np.ndarray:
        if self.max_polar_angle is None:
            return normal
        na = float(np.dot(normal, self.cap_axis))
        cos_cap = float(np.cos(self.max_polar_angle))
        if na >= cos_cap:
            return normal
        perp = normal - na * self.cap_axis
        perp_norm = float(np.linalg.norm(perp))
        if perp_norm <= 1e-12:
            perp = self.u
        else:
            perp = perp / perp_norm
        sin_cap = float(np.sqrt(max(0.0, 1.0 - cos_cap * cos_cap)))
        clamped = cos_cap * self.cap_axis + sin_cap * perp
        return clamped / np.linalg.norm(clamped)

    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if self.max_polar_angle is None:
            cos_theta = float(rng.uniform(-1.0 + 1e-3, 1.0))
        else:
            ang_margin = min(0.05, 0.1 * self.max_polar_angle)
            cos_theta = float(rng.uniform(np.cos(self.max_polar_angle - ang_margin), 1.0))
        sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        n = cos_theta * self.cap_axis + sin_theta * (np.cos(phi) * self.u + np.sin(phi) * self.v)
        n /= np.linalg.norm(n)
        pos = self.center + (self.radius + self.standoff_distance) * n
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
        _, (n0_raw, n1_raw) = self.compute_signed_distance_and_normal(np.stack([start_pos, goal_pos]))
        n0 = self._clamp_normal_to_cap(n0_raw)
        n1 = self._clamp_normal_to_cap(n1_raw)

        psi0 = self._roll_of_rotation(n0, start_rot)
        psi1 = self._roll_of_rotation(n1, goal_rot)
        dpsi = float((psi1 - psi0 + np.pi) % (2.0 * np.pi) - np.pi)

        omega = float(np.arccos(np.clip(np.dot(n0, n1), -1.0, 1.0)))
        r_tcp = self.radius + self.standoff_distance
        arc_len = r_tcp * omega
        steps = max(2, int(np.ceil(max(arc_len / spacing, abs(dpsi) / INTERPOLATION_MAX_ROLL_STEP))) + 1)
        alphas = np.linspace(0.0, 1.0, steps)
        fallback = self.cap_axis if abs(float(np.dot(n0, self.cap_axis))) < 0.9 else self.u
        normals = interpolate_unit_vectors_slerp(n0, n1, alphas, fallback)

        positions = self.center[None, :] + r_tcp * normals
        psis = psi0 + alphas * dpsi
        rotations = np.array(
            [self._rotation_for_normal_and_roll(normals[i], float(psis[i])) for i in range(steps)],
            dtype=float,
        )
        return positions, rotations

    def build_mesh_spec(self) -> dict[str, Any]:
        return {
            "type": "sphere",
            "center": self.center.copy(),
            "radius": self.radius,
            "cap_axis": self.cap_axis.copy(),
            "u": self.u.copy(),
            "v": self.v.copy(),
            "max_polar_angle": self.max_polar_angle,
            "standoff_distance": self.standoff_distance,
        }
