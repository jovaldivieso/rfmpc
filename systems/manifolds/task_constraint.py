"""``TaskConstraint``: abstract m-D TCP equality task-constraint manifold attached to ``TripleIntegratorBase.surface``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import ModuleType
from typing import Any, Mapping

import numpy as np

SURFACE_BOUNDARY_MARGIN = 0.01  # [m] outward tolerance on lateral patch bounds in discrete-step checks
SPHERE_PENETRATION_TOLERANCE = 1e-4  # [m] body-sphere penetration tolerance into a surface body
ROLL_SAMPLE_LIMIT = np.pi / 3  # [rad] roll sampling range around the constrained tool axis
HEMI_EPS = 1e-8  # regularization in half-angle denominator phi at the antipodal singularity
NORM_FLOOR = 1e-12  # [m or dimensionless] denominator floor when normalizing vectors


def as_constant(value: np.ndarray | list[float], like: Any, xp: ModuleType) -> Any:
    """``value`` as an array of the namespace ``xp``, with the dtype and device of ``like``."""
    return xp.asarray(value, dtype=like.dtype, device=like.device)


class TaskConstraint(ABC):
    """Abstract ``m``-dimensional TCP equality constraint ``h(q) = 0`` with optional standoff/body clearance."""

    @property
    @abstractmethod
    def constraint_dim(self) -> int:
        """Number of equality constraint rows ``m`` per configuration."""

    @property
    def tcp_axis_index(self) -> int:
        """Index ``{0, 1, 2}`` of the constrained TCP frame column in ``R_tcp`` (default ``2`` = z-axis)."""
        return 2

    @property
    def has_standoff(self) -> bool:
        """Whether row 0 is a TCP-to-surface standoff distance equality constraint."""
        return False

    @property
    def has_body_clearance(self) -> bool:
        """Whether the constraint defines a physical surface body requiring arm-sphere clearance checks."""
        return False

    @property
    @abstractmethod
    def surface_tolerance(self) -> float:
        """Allowed TCP standoff deviation [m] (0.0 when ``has_standoff`` is False)."""

    @property
    @abstractmethod
    def max_tilt_angle(self) -> float:
        """Allowed angular deviation [rad] between the TCP z-axis and the constraint target direction."""

    @property
    def sphere_margin(self) -> float:
        """Extra arm-body clearance margin [m] above physical surface geometry (0.0 when unused)."""
        return 0.0

    @property
    def num_lateral_constraints(self) -> int:
        """Number of linearized lateral patch-boundary rows per horizon node."""
        return 0

    @property
    def prefers_numpy_cpu(self) -> bool:
        """Whether CPU equality constraint evaluations run faster in the NumPy/C path at any batch size."""
        return False

    @classmethod
    @abstractmethod
    def config_keys(cls) -> set[str]:
        """Allowed YAML keys for this task constraint type."""

    @classmethod
    @abstractmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and normalize a raw ``surface`` mapping into a typed dict."""

    @classmethod
    @abstractmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> TaskConstraint:
        """Instantiate the task constraint from a validated config dictionary."""

    @abstractmethod
    def compute_equality_constraint_and_jacobian(
        self,
        tcp_positions: Any,
        tcp_rotations: Any,
        tcp_pos_jacobians: Any,
        tcp_z_jacobians: Any,
        xp: ModuleType = np,
    ) -> tuple[Any, Any]:
        """Task equality residual ``h (..., m)`` and joint Jacobian ``J_h (..., m, n)`` evaluated with namespace ``xp``."""

    def compute_equality_constraint(
        self,
        tcp_positions: Any,
        tcp_rotations: Any,
        xp: ModuleType = np,
    ) -> Any:
        """Task equality residual ``h (..., m)`` without Jacobians; subclasses may override for speed."""
        prefix = tcp_positions.shape[:-1]
        dummy_jac = xp.zeros((*prefix, 3, 1), dtype=tcp_positions.dtype)
        if hasattr(tcp_positions, "device"):
            dummy_jac = xp.zeros((*prefix, 3, 1), dtype=tcp_positions.dtype, device=tcp_positions.device)
        residual, _ = self.compute_equality_constraint_and_jacobian(
            tcp_positions, tcp_rotations, dummy_jac, dummy_jac, xp=xp
        )
        return residual

    @abstractmethod
    def compute_tcp_surface_errors(self, tcp_positions: np.ndarray, tcp_rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-node standoff distance error [m] (zeros when ``not has_standoff``) and tool tilt angle [rad]."""

    def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Boolean mask indicating whether TCP ``points`` lie inside any active lateral patch bounds."""
        del margin
        pts = np.asarray(points, dtype=float)
        return np.ones(pts.shape[:-1], dtype=bool)

    def linearize_lateral_constraints(
        self,
        tcp_positions: np.ndarray,
        tcp_pos_jacobians: np.ndarray,
        q_trajectory: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linearized lateral patch constraints ``(A_lat (H, L, n), lb_lat (H, L), ub_lat (H, L))``."""
        del tcp_positions, q_trajectory
        horizon, _, n = np.asarray(tcp_pos_jacobians).shape
        return (
            np.zeros((horizon, 0, n), dtype=float),
            np.zeros((horizon, 0), dtype=float),
            np.zeros((horizon, 0), dtype=float),
        )

    def compute_body_clearance_and_normal(
        self, sphere_centers: np.ndarray, *, cutoff_distance: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Clearance ``(...,)`` and outward push normal ``(..., 3)`` for physical surface bodies."""
        del sphere_centers, cutoff_distance
        raise NotImplementedError(f"{type(self).__name__} does not define a physical surface body clearance.")

    def penetrating_rows(self, sphere_centers: np.ndarray, sphere_radii: np.ndarray) -> np.ndarray:
        """For each of the H rows of ``sphere_centers`` (H, S, 3), whether any sphere penetrates the surface body."""
        del sphere_radii
        return np.zeros(len(sphere_centers), dtype=bool)

    def body_penetrates(self, sphere_centers: np.ndarray, sphere_radii: np.ndarray) -> bool:
        """True if any robot bounding sphere penetrates the surface body."""
        if not self.has_body_clearance:
            return False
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
        """True if any node leaves the active constraint bands/bounds or penetrates a physical surface body."""
        pos_errors, tilt_angles = self.compute_tcp_surface_errors(tcp_positions, tcp_rotations)
        if self.has_standoff and np.any(pos_errors > self.surface_tolerance + extra_pos_tol):
            return True
        if np.any(tilt_angles > self.max_tilt_angle + extra_tilt_tol):
            return True
        if not np.all(self.in_bounds(tcp_positions, margin=SURFACE_BOUNDARY_MARGIN)):
            return True
        return self.has_body_clearance and self.body_penetrates(sphere_centers, sphere_radii)

    @abstractmethod
    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample a feasible TCP pose ``(position (3,), rotation (3, 3))`` satisfying the constraint."""

    @property
    def mujoco_attachment(self) -> str | None:
        """Optional MuJoCo end-effector attachment builder key (``None`` when no prop is attached)."""
        return None

    def build_mesh_spec(self) -> dict[str, Any]:
        """Viewer-agnostic specification for rendering."""
        return {"type": "none"}
