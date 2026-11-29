"""Planar rectangular patch surface model."""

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
    ROLL_SAMPLE_LIMIT,
    SurfaceModel,
    as_constant,
)

PLANE_SURFACE_KEYS = COMMON_SURFACE_KEYS | {"center", "normal", "width", "height"}


class PlaneSurface(SurfaceModel):
    """Finite rectangular planar patch centered at ``center`` with unit outward ``normal``."""

    def __init__(
        self,
        *,
        center: np.ndarray | tuple[float, ...],
        normal: np.ndarray | tuple[float, ...],
        width: float,
        height: float,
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
        normal_arr = np.asarray(normal, dtype=float)
        norm = float(np.linalg.norm(normal_arr))
        if norm <= NORM_FLOOR:
            raise ConfigurationError("'surface.normal' must be non-zero.")
        self.normal = normal_arr / norm
        self.width = float(width)
        self.height = float(height)

        helper = np.array([1.0, 0.0, 0.0]) if abs(self.normal[2]) >= 0.9 else np.array([0.0, 0.0, 1.0])
        self.u = np.cross(helper, self.normal)
        self.u = self.u / np.linalg.norm(self.u)
        self.v = np.cross(self.normal, self.u)

        # Base frame with z0 pointing into the surface (-normal), x0 = v, y0 = z0 x x0 = u (right-handed).
        self._z0 = -self.normal
        self._x0 = self.v
        self._y0 = np.cross(self._z0, self._x0)

    @classmethod
    def config_keys(cls) -> set[str]:
        return set(PLANE_SURFACE_KEYS)

    @classmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        require_only_known_keys(raw_surface, cls.config_keys(), context="'surface' config")
        for required in ("center", "normal", "width", "height"):
            if required not in raw_surface:
                raise ConfigurationError(f"'surface.{required}' is required for a plane surface.")
        center = read_vector(raw_surface, "center", 3, ())
        normal_raw = np.array(read_vector(raw_surface, "normal", 3, ()), dtype=float)
        norm = float(np.linalg.norm(normal_raw))
        if norm <= NORM_FLOOR:
            raise ConfigurationError("'surface.normal' must have non-zero norm.")
        width = read_float(raw_surface, "width", 0.0)
        height = read_float(raw_surface, "height", 0.0)
        if width <= 0 or height <= 0:
            raise ConfigurationError("'surface.width' and 'surface.height' must be positive.")
        return {
            "type": "plane",
            "center": list(center),
            "normal": (normal_raw / norm).tolist(),
            "width": width,
            "height": height,
            **SurfaceModel.read_common_fields(raw_surface),
        }

    @classmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> PlaneSurface:
        return cls(
            center=surface_config["center"],
            normal=surface_config["normal"],
            width=surface_config["width"],
            height=surface_config["height"],
            standoff_distance=surface_config["standoff_distance"],
            surface_tolerance=surface_config["surface_tolerance"],
            max_tilt_angle=surface_config["max_tilt_angle"],
            sphere_margin=surface_config["sphere_margin"],
        )

    def compute_signed_distance_and_normal(self, points: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray]:
        normal = as_constant(self.normal, points, xp)
        distances = (points - as_constant(self.center, points, xp)) @ normal
        return distances, normal * xp.ones_like(points)

    def compute_signed_distance_normal_and_shape(
        self, points: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        distances, normals = self.compute_signed_distance_and_normal(points, xp)
        shape = xp.zeros((*points.shape[:-1], 3, 3), dtype=points.dtype, device=points.device)
        return distances, normals, shape

    def _chart_pole_and_basis(self, normals: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(xp.broadcast_to(as_constant(axis, normals, xp), normals.shape) for axis in (self.normal, self.u, self.v))

    def _uv_coords(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = np.asarray(points, dtype=float) - self.center
        return rel @ self.u, rel @ self.v

    def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        u_coord, v_coord = self._uv_coords(points)
        return (np.abs(u_coord) <= self.width / 2.0 + margin) & (np.abs(v_coord) <= self.height / 2.0 + margin)

    def compute_body_clearances(self, sphere_centers: np.ndarray) -> np.ndarray:
        """Distance from each sphere center to the finite patch with the half-space behind it (zero inside)."""
        distances, _ = self.compute_signed_distance_and_normal(sphere_centers)
        u_coord, v_coord = self._uv_coords(sphere_centers)
        du = np.maximum(np.abs(u_coord) - 0.5 * self.width, 0.0)
        dv = np.maximum(np.abs(v_coord) - 0.5 * self.height, 0.0)
        return np.hypot(np.maximum(distances, 0.0), np.hypot(du, dv))

    @property
    def num_lateral_constraints(self) -> int:
        return 2

    def linearize_lateral_constraints(
        self,
        tcp_positions: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        q_traj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_coord, v_coord = self._uv_coords(tcp_positions)
        a_u = np.einsum("c,hcn->hn", self.u, tcp_pos_jacobians)
        a_v = np.einsum("c,hcn->hn", self.v, tcp_pos_jacobians)
        shift_u = np.einsum("hn,hn->h", a_u, q_traj) - u_coord
        shift_v = np.einsum("hn,hn->h", a_v, q_traj) - v_coord
        half_w, half_h = self.width / 2.0, self.height / 2.0
        A = np.stack([a_u, a_v], axis=1)
        lb = np.stack([-half_w + shift_u, -half_h + shift_v], axis=1)
        ub = np.stack([half_w + shift_u, half_h + shift_v], axis=1)
        return A, lb, ub

    def _rotation_for_roll(self, roll: float) -> np.ndarray:
        x = np.cos(roll) * self._x0 + np.sin(roll) * self._y0
        y = np.cross(self._z0, x)
        return np.column_stack([x, y, self._z0])

    def _roll_of_rotation(self, rotation: np.ndarray) -> float:
        x_axis = np.asarray(rotation, dtype=float)[:, 0]
        return float(np.arctan2(np.dot(self._y0, x_axis), np.dot(self._x0, x_axis)))

    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        half_w = max(0.0, self.width / 2.0 - min(0.02, 0.1 * self.width))
        half_h = max(0.0, self.height / 2.0 - min(0.02, 0.1 * self.height))
        su = float(rng.uniform(-half_w, half_w))
        sv = float(rng.uniform(-half_h, half_h))
        roll = float(rng.uniform(-ROLL_SAMPLE_LIMIT, ROLL_SAMPLE_LIMIT))
        position = self.center + su * self.u + sv * self.v + self.standoff_distance * self.normal
        return position, self._rotation_for_roll(roll)

    def interpolate_poses(
        self,
        start_pos: np.ndarray,
        start_rot: np.ndarray,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        spacing: float = 0.03,
    ) -> tuple[np.ndarray, np.ndarray]:
        u0, v0 = self._uv_coords(np.asarray(start_pos, dtype=float))
        u1, v1 = self._uv_coords(np.asarray(goal_pos, dtype=float))
        u0 = float(np.clip(u0, -self.width / 2.0, self.width / 2.0))
        u1 = float(np.clip(u1, -self.width / 2.0, self.width / 2.0))
        v0 = float(np.clip(v0, -self.height / 2.0, self.height / 2.0))
        v1 = float(np.clip(v1, -self.height / 2.0, self.height / 2.0))

        psi0 = self._roll_of_rotation(start_rot)
        psi1 = self._roll_of_rotation(goal_rot)
        dpsi = float((psi1 - psi0 + np.pi) % (2.0 * np.pi) - np.pi)

        dist = float(np.hypot(u1 - u0, v1 - v0))
        steps = max(2, int(np.ceil(max(dist / spacing, abs(dpsi) / INTERPOLATION_MAX_ROLL_STEP))) + 1)
        alphas = np.linspace(0.0, 1.0, steps)
        us = u0 + alphas * (u1 - u0)
        vs = v0 + alphas * (v1 - v0)
        psis = psi0 + alphas * dpsi

        positions = (
            self.center[None, :]
            + us[:, None] * self.u[None, :]
            + vs[:, None] * self.v[None, :]
            + self.standoff_distance * self.normal[None, :]
        )
        rotations = np.array([self._rotation_for_roll(float(psi)) for psi in psis], dtype=float)
        return positions, rotations

    def build_mesh_spec(self) -> dict[str, Any]:
        return {
            "type": "plane",
            "center": self.center.copy(),
            "normal": self.normal.copy(),
            "u": self.u.copy(),
            "v": self.v.copy(),
            "width": self.width,
            "height": self.height,
            "standoff_distance": self.standoff_distance,
        }
