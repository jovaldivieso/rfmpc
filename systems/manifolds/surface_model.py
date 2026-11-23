"""``SurfaceModel``: signed-distance surface manifold abstraction for constrained manipulation (wiping, painting).

A surface constraint is attached optionally to ``TripleIntegratorBase.surface`` (configured via ``surface:`` in a
scene YAML). Each concrete geometry (plane, sphere, etc.) implements its signed distance and unit normal (plus shape
operator), active patch bounds, lateral half-spaces, pose sampling, surface geodesic interpolation, and viewer mesh spec;
the two-chart Weingarten residual/Jacobian math lives once on ``SurfaceModel``. The signed distance, chart and residual
take the array namespace ``xp`` of their inputs (``numpy`` by default, ``torch`` for the flow manifold), so the
projector's QP linearization and the flow's tangent projection evaluate the same code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import ModuleType
from typing import Any, Mapping

import numpy as np

from systems.config_fields import read_float
from systems.configuration_error import ConfigurationError

SURFACE_BOUNDARY_MARGIN = 0.01  # [m] outward tolerance on lateral patch bounds in discrete-step checks
SPHERE_PENETRATION_TOLERANCE = 1e-4  # [m] body-sphere penetration tolerance into the surface
ROLL_SAMPLE_LIMIT = np.pi / 3  # [rad] roll range sampled around the inward surface normal
HEMI_EPS = 1e-8  # regularization in phi = sqrt(0.5 * (1 - n . z) + HEMI_EPS) at the inverted anti-normal pole

COMMON_SURFACE_KEYS = {
    "type",
    "standoff_distance",
    "surface_tolerance",
    "max_tilt_angle",
    "sphere_margin",
}


def as_constant(value: np.ndarray | list[float], like: Any, xp: ModuleType) -> Any:
    """``value`` as an array of the namespace ``xp``, with the dtype and device of ``like``."""
    return xp.asarray(value, dtype=like.dtype, device=like.device)


class SurfaceModel(ABC):
    """Abstract signed-distance surface manifold for constrained TCP tracking and body avoidance."""

    @staticmethod
    def read_common_fields(raw_surface: Mapping[str, Any]) -> dict[str, float]:
        """Validate and extract common surface parameters shared across surface geometries."""
        standoff_distance = read_float(raw_surface, "standoff_distance", 0.05)
        if standoff_distance < 0:
            raise ConfigurationError("'surface.standoff_distance' must be non-negative.")

        surface_tolerance = read_float(raw_surface, "surface_tolerance", 0.005)
        if surface_tolerance <= 0:
            raise ConfigurationError("'surface.surface_tolerance' must be positive.")

        max_tilt_angle = read_float(raw_surface, "max_tilt_angle", 0.15)
        if not 0 < max_tilt_angle < np.pi / 2:
            raise ConfigurationError("'surface.max_tilt_angle' must be in (0, pi/2).")

        sphere_margin = read_float(raw_surface, "sphere_margin", 0.005)
        if sphere_margin < 0:
            raise ConfigurationError("'surface.sphere_margin' must be non-negative.")

        return {
            "standoff_distance": standoff_distance,
            "surface_tolerance": surface_tolerance,
            "max_tilt_angle": max_tilt_angle,
            "sphere_margin": sphere_margin,
        }

    def __init__(
        self,
        *,
        standoff_distance: float,
        surface_tolerance: float,
        max_tilt_angle: float,
        sphere_margin: float,
    ) -> None:
        self.standoff_distance = float(standoff_distance)
        self.surface_tolerance = float(surface_tolerance)
        self.max_tilt_angle = float(max_tilt_angle)
        self.sphere_margin = float(sphere_margin)

    @classmethod
    @abstractmethod
    def config_keys(cls) -> set[str]:
        """Allowed YAML keys for this surface type."""

    @classmethod
    @abstractmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and normalize a raw ``surface`` mapping into a typed dict."""

    @classmethod
    @abstractmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> SurfaceModel:
        """Instantiate the surface from a validated config dictionary."""

    @abstractmethod
    def signed_distance_and_normal(self, points: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray]:
        """Signed distances ``(...,)`` and unit outward normals ``(..., 3)`` into the robot's free side (``d > 0``)."""

    @abstractmethod
    def signed_distance_normal_and_shape(
        self, points: np.ndarray, xp: ModuleType = np
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed distances ``(...,)``, unit normals ``(..., 3)``, and shape operator ``S = dn/dp (..., 3, 3)``."""

    @abstractmethod
    def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Boolean mask ``(H,)`` indicating whether TCP ``points`` project inside the active surface patch."""

    @property
    @abstractmethod
    def num_lateral_constraints(self) -> int:
        """Number of linearized lateral patch-boundary rows per horizon node."""

    @abstractmethod
    def lateral_constraints(
        self,
        tcp_positions: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        q_traj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linearized lateral patch constraints ``(A_lat (H, L, n), lb_lat (H, L), ub_lat (H, L))``."""

    @abstractmethod
    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample a standoff TCP pose ``(position (3,), rotation (3, 3))`` on the surface."""

    @abstractmethod
    def interpolate_poses(
        self,
        start_pos: np.ndarray,
        start_rot: np.ndarray,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        spacing: float = 0.03,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Smooth path ``(positions (M, 3), rotations (M, 3, 3))`` staying on the standoff surface."""

    @abstractmethod
    def mesh_spec(self) -> dict[str, Any]:
        """Viewer-agnostic surface geometry specification for rendering."""

    def _chart_pole_and_basis(self, normals: np.ndarray, xp: ModuleType = np) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Two-chart stereographic pole ``a_pole`` with ``n . a_pole >= 0`` and orthonormal ``a_pole``-tangent ``(u, v)``."""
        e_z = as_constant([0.0, 0.0, 1.0], normals, xp)
        a_pole = xp.where((normals[..., 2] >= 0.0)[..., None], e_z, -e_z)
        u = xp.broadcast_to(as_constant([1.0, 0.0, 0.0], normals, xp), normals.shape)
        v = xp.broadcast_to(as_constant([0.0, 1.0, 0.0], normals, xp), normals.shape)
        return a_pole, u, v

    def equality_constraint_and_jacobian(
        self,
        tcp_positions: np.ndarray,
        tcp_rotations: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        tcp_z_jacobians: np.ndarray,
        xp: ModuleType = np,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Curvature-aware two-chart half-angle surface equality residual ``[d - standoff, h_1, h_2]`` and Jacobian."""
        distances, normals, shape_op = self.signed_distance_normal_and_shape(tcp_positions, xp)
        a_pole, u, v = self._chart_pole_and_basis(normals, xp)
        z_tcp = tcp_rotations[..., :, 2]

        h0 = distances - self.standoff_distance
        j0 = xp.einsum("...c,...cn->...n", normals, tcp_pos_jacobians)

        s = 1.0 + xp.einsum("...c,...c->...", normals, a_pole)
        an = a_pole + normals
        beta = xp.einsum("...c,...c->...", an, z_tcp)
        nz = xp.einsum("...c,...c->...", normals, z_tcp)
        phi_sq = (0.5 * (1.0 - nz)).clip(min=0.0) + HEMI_EPS
        phi = xp.sqrt(phi_sq)

        h_list, j_list = [h0], [j0]
        for w in (u, v):
            alpha = xp.einsum("...c,...c->...", normals, w)
            t_w = w - (alpha / s)[..., None] * an
            h_w = xp.einsum("...c,...c->...", t_w, z_tcp) / phi
            v_w = (
                -(beta / s)[..., None] * w
                - (alpha / s)[..., None] * z_tcp
                + (alpha * beta / (s * s))[..., None] * a_pole
            )
            coeff = (h_w / (4.0 * phi_sq))[..., None]
            dh_dz = t_w / phi[..., None] + coeff * normals
            dh_dn = v_w / phi[..., None] + coeff * z_tcp
            g_w = xp.einsum("...i,...ij->...j", dh_dn, shape_op)
            j_w = xp.einsum("...c,...cn->...n", dh_dz, tcp_z_jacobians) + xp.einsum(
                "...c,...cn->...n", g_w, tcp_pos_jacobians
            )
            h_list.append(h_w)
            j_list.append(j_w)
        return xp.stack(h_list, -1), xp.stack(j_list, -2)

    def tcp_surface_errors(self, tcp_positions: np.ndarray, tcp_rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-node standoff distance error ``|d - d_target|`` [m] and tool tilt angle ``acos(-n . z_tcp)`` [rad]."""
        distances, normals = self.signed_distance_and_normal(np.asarray(tcp_positions, dtype=float))
        pos_errors = np.abs(distances - self.standoff_distance)
        z_tcp = np.asarray(tcp_rotations, dtype=float)[..., :, 2]
        cos_tilt = np.clip(np.einsum("...c,...c->...", -normals, z_tcp), -1.0, 1.0)
        tilt_angles = np.arccos(cos_tilt)
        return pos_errors, tilt_angles

    def body_clearance_and_normal(self, sphere_centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clearance ``(...,)`` and outward push normal ``(..., 3)`` of the arm's spheres in the projection's rows; the
        penetration check (``body_clearances``) reads it unless a surface refines it."""
        return self.signed_distance_and_normal(sphere_centers)

    def body_clearances(self, sphere_centers: np.ndarray) -> np.ndarray:
        """Distance ``(...,)`` from each sphere center to the surface body (negative behind it)."""
        clearances, _ = self.body_clearance_and_normal(sphere_centers)
        return clearances

    def penetrating_rows(self, sphere_centers: np.ndarray, sphere_radii: np.ndarray) -> np.ndarray:
        """For each of the H rows of ``sphere_centers`` (H, S, 3), whether a sphere of ``sphere_radii`` (S,) penetrates
        the surface body."""
        clearances = self.body_clearances(np.asarray(sphere_centers, dtype=float))
        return np.any(clearances < np.asarray(sphere_radii, dtype=float) - SPHERE_PENETRATION_TOLERANCE, axis=-1)

    def body_penetrates(self, sphere_centers: np.ndarray, sphere_radii: np.ndarray) -> bool:
        """True if any robot bounding sphere penetrates the surface body."""
        return bool(np.any(self.penetrating_rows(sphere_centers, sphere_radii)))

    def violates(
        self,
        tcp_positions: np.ndarray,
        tcp_rotations: np.ndarray,
        sphere_centers: np.ndarray,
        sphere_radii: np.ndarray,
        extra_pos_tol: float = 0.0,
        extra_tilt_tol: float = 0.0,
    ) -> bool:
        """True if any node leaves the standoff band, tilt cone, active patch, or penetrates with a link sphere."""
        pos_errors, tilt_angles = self.tcp_surface_errors(tcp_positions, tcp_rotations)
        if np.any(pos_errors > self.surface_tolerance + extra_pos_tol):
            return True
        if np.any(tilt_angles > self.max_tilt_angle + extra_tilt_tol):
            return True
        if not np.all(self.in_bounds(tcp_positions, margin=SURFACE_BOUNDARY_MARGIN)):
            return True
        return self.body_penetrates(sphere_centers, sphere_radii)
