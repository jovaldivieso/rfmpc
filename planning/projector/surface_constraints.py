"""Linearized surface-manifold and arm-body clearance constraints for ``AcadosKinematicGraph``."""

from __future__ import annotations

import numpy as np

from systems.manifolds.surface_model import SurfaceModel
from systems.triple_integrator_base import TripleIntegratorBase

TILT_CONSTRAINT_SCALE = 0.1  # scales half-angle tilt rows so 0.01 rad corresponds to 0.001 m slack


def num_tcp_rows(surface: SurfaceModel) -> int:
    """Linearized TCP surface rows per stage: 1 standoff + 2 tangent tilt + L lateral bounds."""
    return 3 + surface.num_lateral_constraints


def num_tcp_slacks(surface: SurfaceModel) -> int:
    """Slack variables dedicated to TCP surface rows per stage."""
    return 2 + (1 if surface.num_lateral_constraints > 0 else 0)


def surface_slack_indices(surface: SurfaceModel, num_spheres: int, include_tcp: bool = True) -> np.ndarray:
    """Local slack index for each row of ``linearize_surface_constraints``."""
    if not include_tcp:
        return np.arange(num_spheres, dtype=int)
    indices = [0, 1, 1] + [2] * surface.num_lateral_constraints
    offset = num_tcp_slacks(surface)
    return np.concatenate([np.array(indices, dtype=int), offset + np.arange(num_spheres, dtype=int)])


def linearize_surface_constraints(
    simulator: TripleIntegratorBase,
    q_trajectory: np.ndarray,
    include_tcp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order Taylor linearization ``lb <= A q <= ub`` across ``H`` nodes around ``q_trajectory``.

    When ``include_tcp`` is True, returns ``(A (H, P_surf, n), lb, ub)`` with TCP standoff, scaled half-angle tilt,
    and lateral patch rows followed by ``S`` arm-sphere clearances; when False, returns only the ``S`` one-sided
    arm-sphere clearances.
    """
    surface = simulator.surface
    if surface is None:
        raise RuntimeError("Surface constraints requested on a system without an attached surface.")

    q_traj = np.asarray(q_trajectory, dtype=float)[:, : simulator.n]
    horizon = len(q_traj)
    sphere_centers, sphere_jacobians, sphere_radii = simulator.collision_spheres_along(q_traj)

    A_blocks, lb_blocks, ub_blocks = [], [], []
    if include_tcp:
        tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians = simulator.tcp_kinematics_along(q_traj)
        h, j_h = surface.equality_constraint_and_jacobian(
            tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians
        )
        a_standoff = j_h[:, 0, :]
        shift_standoff = np.einsum("hn,hn->h", a_standoff, q_traj) - h[:, 0]
        A_blocks.append(a_standoff[:, None, :])
        lb_blocks.append((-surface.surface_tolerance + shift_standoff)[:, None])
        ub_blocks.append((surface.surface_tolerance + shift_standoff)[:, None])

        tilt_bound = 2.0 * np.sin(0.5 * surface.max_tilt_angle) / np.sqrt(2.0)
        for idx in (1, 2):
            a_t = j_h[:, idx, :]
            shift_t = np.einsum("hn,hn->h", a_t, q_traj) - h[:, idx]
            A_blocks.append((TILT_CONSTRAINT_SCALE * a_t)[:, None, :])
            lb_blocks.append((TILT_CONSTRAINT_SCALE * (-tilt_bound + shift_t))[:, None])
            ub_blocks.append((TILT_CONSTRAINT_SCALE * (tilt_bound + shift_t))[:, None])

        if surface.num_lateral_constraints > 0:
            a_lat, lb_lat, ub_lat = surface.lateral_constraints(tcp_positions, tcp_pos_jacobians, q_traj)
            A_blocks.append(a_lat)
            lb_blocks.append(lb_lat)
            ub_blocks.append(ub_lat)

    d_sph, n_sph = surface.signed_distance_and_normal(sphere_centers)
    a_sph = np.einsum("hsc,hscn->hsn", n_sph, sphere_jacobians)
    lb_sph = (
        (np.asarray(sphere_radii, dtype=float)[None, :] + surface.sphere_margin)
        - d_sph
        + np.einsum("hsn,hn->hs", a_sph, q_traj)
    )
    ub_sph = np.full((horizon, sphere_centers.shape[1]), np.inf)

    A_blocks.append(a_sph)
    lb_blocks.append(lb_sph)
    ub_blocks.append(ub_sph)

    return (
        np.concatenate(A_blocks, axis=1),
        np.concatenate(lb_blocks, axis=1),
        np.concatenate(ub_blocks, axis=1),
    )
