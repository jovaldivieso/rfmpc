"""Upright TCP-axis alignment constraint (``m = 2`` equality residuals, configurable tool axis)."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Mapping

import numpy as np

from systems.config_fields import read_float, read_vector, require_only_known_keys
from systems.configuration_error import ConfigurationError
from systems.manifolds.task_constraint import (
    HEMI_EPS,
    NORM_FLOOR,
    ROLL_SAMPLE_LIMIT,
    TaskConstraint,
    as_constant,
)

UPRIGHT_KEYS = {"type", "tcp_axis", "axis", "max_tilt_angle", "workspace_box", "roll_limit"}
TCP_AXIS_MAP: dict[str, int] = {"x": 0, "y": 1, "z": 2}
DEFAULT_TCP_AXIS = "x"  # TCP x-axis upright => horizontal gripper holding a cylinder/glass from the side
DEFAULT_UPRIGHT_AXIS = (0.0, 0.0, 1.0)  # world +z vertical upward
DEFAULT_MAX_TILT_ANGLE = 0.15  # [rad]
DEFAULT_WORKSPACE_BOX: dict[str, list[float]] = {
    "x": [0.32, 0.68],
    "y": [-0.42, 0.42],
    "z": [0.22, 0.58],
}


def _orthonormal_tangent_pair(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct a right-handed orthonormal pair ``(u, v)`` perpendicular to unit ``axis`` with ``u x v = axis``."""
    helper = np.array([1.0, 0.0, 0.0], dtype=float) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=float)
    u = helper - float(np.dot(helper, axis)) * axis
    u /= max(float(np.linalg.norm(u)), NORM_FLOOR)
    v = np.cross(axis, u)
    return u, v


def _parse_tcp_axis(raw_axis: Any) -> str:
    if raw_axis is None:
        return DEFAULT_TCP_AXIS
    if not isinstance(raw_axis, str) or raw_axis not in TCP_AXIS_MAP:
        raise ConfigurationError(f"'surface.tcp_axis' must be one of {tuple(TCP_AXIS_MAP)}, got {raw_axis!r}.")
    return raw_axis


def _parse_workspace_box(raw_box: Any) -> dict[str, list[float]]:
    if raw_box is None:
        return {k: list(v) for k, v in DEFAULT_WORKSPACE_BOX.items()}
    if not isinstance(raw_box, Mapping):
        raise ConfigurationError(f"'surface.workspace_box' must be a mapping, got {type(raw_box).__name__}.")
    require_only_known_keys(raw_box, {"x", "y", "z"}, context="'surface.workspace_box'")
    box: dict[str, list[float]] = {}
    for coord in ("x", "y", "z"):
        if coord not in raw_box:
            raise ConfigurationError(f"'surface.workspace_box.{coord}' is required when 'workspace_box' is set.")
        bounds = list(read_vector(raw_box, coord, 2, ()))
        if not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
            raise ConfigurationError(f"'surface.workspace_box.{coord}' must satisfy lo < hi.")
        box[coord] = [float(bounds[0]), float(bounds[1])]
    return box


class UprightConstraint(TaskConstraint):
    """Two-dimensional TCP axis alignment constraint ``R_tcp[:, tcp_axis] = axis`` in half-angle coordinates."""

    def __init__(
        self,
        *,
        tcp_axis: str = DEFAULT_TCP_AXIS,
        axis: np.ndarray | tuple[float, ...] = DEFAULT_UPRIGHT_AXIS,
        max_tilt_angle: float = DEFAULT_MAX_TILT_ANGLE,
        workspace_box: Mapping[str, list[float]] | None = None,
        roll_limit: float = ROLL_SAMPLE_LIMIT,
    ) -> None:
        self._tcp_axis = _parse_tcp_axis(tcp_axis)
        self._tcp_axis_index = TCP_AXIS_MAP[self._tcp_axis]

        axis_arr = np.asarray(axis, dtype=float)
        if axis_arr.shape != (3,) or not np.all(np.isfinite(axis_arr)):
            raise ConfigurationError("'surface.axis' must be a finite 3-vector.")
        norm = float(np.linalg.norm(axis_arr))
        if norm <= NORM_FLOOR:
            raise ConfigurationError("'surface.axis' must have non-zero norm.")
        self._axis = axis_arr / norm
        self._u, self._v = _orthonormal_tangent_pair(self._axis)

        self._max_tilt_angle = float(max_tilt_angle)
        if not 0.0 < self._max_tilt_angle < np.pi / 2.0:
            raise ConfigurationError("'surface.max_tilt_angle' must be in (0, pi/2).")

        self._workspace_box = _parse_workspace_box(workspace_box)
        self._low = np.array([self._workspace_box[c][0] for c in ("x", "y", "z")], dtype=float)
        self._high = np.array([self._workspace_box[c][1] for c in ("x", "y", "z")], dtype=float)

        self._roll_limit = float(roll_limit)
        if not 0.0 < self._roll_limit <= np.pi:
            raise ConfigurationError("'surface.roll_limit' must be in (0, pi].")

    @property
    def constraint_dim(self) -> int:
        return 2

    @property
    def tcp_axis(self) -> str:
        """Name of the constrained TCP frame axis (``'x'``, ``'y'``, or ``'z'``)."""
        return self._tcp_axis

    @property
    def tcp_axis_index(self) -> int:
        return self._tcp_axis_index

    @property
    def surface_tolerance(self) -> float:
        return 0.0

    @property
    def max_tilt_angle(self) -> float:
        return self._max_tilt_angle

    @property
    def axis(self) -> np.ndarray:
        """Target world unit vector aligned with the selected TCP frame axis."""
        return self._axis.copy()

    @classmethod
    def config_keys(cls) -> set[str]:
        return set(UPRIGHT_KEYS)

    @classmethod
    def validate_config(cls, raw_surface: Mapping[str, Any]) -> dict[str, Any]:
        require_only_known_keys(raw_surface, cls.config_keys(), context="'surface' config")
        tcp_axis = _parse_tcp_axis(raw_surface.get("tcp_axis"))
        axis_raw = np.asarray(
            read_vector(raw_surface, "axis", 3, DEFAULT_UPRIGHT_AXIS), dtype=float
        )
        norm = float(np.linalg.norm(axis_raw))
        if not np.all(np.isfinite(axis_raw)) or norm <= NORM_FLOOR:
            raise ConfigurationError("'surface.axis' must be finite with non-zero norm.")
        max_tilt = read_float(raw_surface, "max_tilt_angle", DEFAULT_MAX_TILT_ANGLE)
        if not 0.0 < max_tilt < np.pi / 2.0:
            raise ConfigurationError("'surface.max_tilt_angle' must be in (0, pi/2).")
        roll_limit = read_float(raw_surface, "roll_limit", float(ROLL_SAMPLE_LIMIT))
        if not 0.0 < roll_limit <= np.pi:
            raise ConfigurationError("'surface.roll_limit' must be in (0, pi].")
        box = _parse_workspace_box(raw_surface.get("workspace_box"))
        return {
            "type": "upright",
            "tcp_axis": tcp_axis,
            "axis": (axis_raw / norm).tolist(),
            "max_tilt_angle": max_tilt,
            "workspace_box": box,
            "roll_limit": roll_limit,
        }

    @classmethod
    def from_config(cls, surface_config: Mapping[str, Any]) -> UprightConstraint:
        return cls(
            tcp_axis=surface_config["tcp_axis"],
            axis=surface_config["axis"],
            max_tilt_angle=surface_config["max_tilt_angle"],
            workspace_box=surface_config["workspace_box"],
            roll_limit=surface_config["roll_limit"],
        )

    def compute_equality_constraint(
        self,
        tcp_positions: Any,
        tcp_rotations: Any,
        xp: ModuleType = np,
    ) -> Any:
        """Half-angle upright residuals ``h = [u . e_tcp, v . e_tcp] / phi`` for ``e_tcp = R_tcp[:, tcp_axis]``.

        Formula (own derivation):
            phi(q) = sqrt(0.5 * (1 + a . e_tcp(q)) + HEMI_EPS),
            h_w(q) = (w . e_tcp(q)) / phi(q)   for w in {u, v},   (u, v, a) orthonormal,
            so ||h(q)||_2 = 2 sin(theta / 2) up to HEMI_EPS without antipodal singularity.

        Shapes & units: ``tcp_positions (..., 3)`` [m], ``tcp_rotations (..., 3, 3)`` -> ``h (..., 2)`` [rad].
        """
        del tcp_positions
        e_tcp = tcp_rotations[..., :, self._tcp_axis_index]
        axis = as_constant(self._axis, e_tcp, xp)
        u = as_constant(self._u, e_tcp, xp)
        v = as_constant(self._v, e_tcp, xp)
        ae = xp.einsum("...c,c->...", e_tcp, axis)
        phi = xp.sqrt((0.5 * (1.0 + ae)).clip(min=0.0) + HEMI_EPS)
        h1 = xp.einsum("...c,c->...", e_tcp, u) / phi
        h2 = xp.einsum("...c,c->...", e_tcp, v) / phi
        return xp.stack([h1, h2], -1)

    def compute_equality_constraint_and_jacobian(
        self,
        tcp_positions: Any,
        tcp_rotations: Any,
        tcp_pos_jacobians: Any,
        tcp_z_jacobians: Any,
        xp: ModuleType = np,
    ) -> tuple[Any, Any]:
        """Exact half-angle upright residuals ``h (..., 2)`` and joint Jacobian ``J_h (..., 2, n)``.

        Formula (own derivation):
            phi     = sqrt(0.5 * (1 + a . e_tcp) + HEMI_EPS),   e_tcp = R_tcp[:, tcp_axis],
            h_w     = (w . e_tcp) / phi,   w in {u, v},
            dh_de   = w / phi - (h_w / (4 phi^2)) a,
            J_{h_w} = dh_de^T J_{e_tcp}(q) in R^{1 x n}, where ``tcp_z_jacobians`` supplies ``J_{e_tcp}``.

        Shapes & frames (world frame, radians / joint angles):
            ``tcp_positions (..., 3)``, ``tcp_rotations (..., 3, 3)``,
            ``tcp_pos_jacobians (..., 3, n)``, ``tcp_z_jacobians (..., 3, n)``
            -> ``(h (..., 2), J_h (..., 2, n))``.
        """
        del tcp_positions, tcp_pos_jacobians
        e_tcp = tcp_rotations[..., :, self._tcp_axis_index]
        axis = as_constant(self._axis, e_tcp, xp)
        u = as_constant(self._u, e_tcp, xp)
        v = as_constant(self._v, e_tcp, xp)

        ae = xp.einsum("...c,c->...", e_tcp, axis)
        phi_sq = (0.5 * (1.0 + ae)).clip(min=0.0) + HEMI_EPS
        phi = xp.sqrt(phi_sq)

        h1 = xp.einsum("...c,c->...", e_tcp, u) / phi
        h2 = xp.einsum("...c,c->...", e_tcp, v) / phi

        inv_phi = 1.0 / phi[..., None]
        dh1_de = u * inv_phi - (h1 / (4.0 * phi_sq))[..., None] * axis
        dh2_de = v * inv_phi - (h2 / (4.0 * phi_sq))[..., None] * axis

        j1 = xp.einsum("...c,...cn->...n", dh1_de, tcp_z_jacobians)
        j2 = xp.einsum("...c,...cn->...n", dh2_de, tcp_z_jacobians)
        return xp.stack([h1, h2], -1), xp.stack([j1, j2], -2)

    def compute_tcp_surface_errors(
        self, tcp_positions: np.ndarray, tcp_rotations: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero standoff errors ``(...,)`` and tilt angles ``acos(clip(R_tcp[:, tcp_axis] . axis, -1, 1))`` [rad]."""
        pos = np.asarray(tcp_positions, dtype=float)
        e_tcp = np.asarray(tcp_rotations, dtype=float)[..., :, self._tcp_axis_index]
        cos_tilt = np.clip(np.einsum("...c,c->...", e_tcp, self._axis), -1.0, 1.0)
        return np.zeros(pos.shape[:-1], dtype=float), np.arccos(cos_tilt)

    def sample_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw a TCP position in ``workspace_box`` and a yaw/roll in ``[-roll_limit, roll_limit]`` around ``axis``."""
        position = rng.uniform(self._low, self._high)
        angle = float(rng.uniform(-self._roll_limit, self._roll_limit))
        if self._tcp_axis_index == 2:
            x_axis = np.cos(angle) * self._u + np.sin(angle) * self._v
            return position, np.column_stack([x_axis, np.cross(self._axis, x_axis), self._axis])

        radial = np.array([position[0], position[1], 0.0], dtype=float)
        ref_perp = radial - float(np.dot(radial, self._axis)) * self._axis
        ref_norm = float(np.linalg.norm(ref_perp))
        if ref_norm <= NORM_FLOOR:
            ref_perp = self._u
        else:
            ref_perp /= ref_norm
        ref_ortho = np.cross(self._axis, ref_perp)
        z_tcp = np.cos(angle) * ref_perp + np.sin(angle) * ref_ortho
        if self._tcp_axis_index == 0:
            y_tcp = np.cross(z_tcp, self._axis)
            return position, np.column_stack([self._axis, y_tcp, z_tcp])
        x_tcp = np.cross(self._axis, z_tcp)
        return position, np.column_stack([x_tcp, self._axis, z_tcp])

    def build_mesh_spec(self) -> dict[str, Any]:
        return {"type": "upright", "tcp_axis": self._tcp_axis, "axis": self._axis.copy()}
