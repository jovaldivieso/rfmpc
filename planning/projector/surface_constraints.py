"""Linearized TCP surface-manifold and arm-body clearance constraints for ``AcadosKinematicGraph``."""

from __future__ import annotations

import numpy as np

from systems.manifolds.task_constraint import TaskConstraint
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

TILT_CONSTRAINT_SCALE = 0.1  # scales half-angle tilt rows so 0.01 rad corresponds to 0.001 m slack


def num_tcp_slacks(surface: TaskConstraint) -> int:
    """Slack variables dedicated to TCP task-constraint rows per stage."""
    return int(surface.has_standoff) + 1 + (1 if surface.num_lateral_constraints > 0 else 0)


def tcp_slack_indices(surface: TaskConstraint) -> np.ndarray:
    """Local slack index for each row of ``linearize_tcp_surface_constraints``."""
    if surface.has_standoff:
        return np.array([0, 1, 1] + [2] * surface.num_lateral_constraints, dtype=int)
    return np.array([0, 0] + [1] * surface.num_lateral_constraints, dtype=int)


def linearize_tcp_surface_constraints(
    simulator: TripleIntegratorBase,
    q_trajectory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order Taylor linearization ``lb <= A q <= ub`` of TCP constraint rows across ``H`` nodes.

    Linearizes optional standoff ``|h_0| <= tol``, scaled half-angle tilt
    ``|h_w| <= 2 sin(max_tilt / 2) / sqrt(2)`` (inscribing an ``l_inf`` box inside the ``l_2`` tilt disk
    ``||h_tilt||_2 = 2 sin(theta / 2) <= 2 sin(max_tilt / 2)`` so each row is bounded independently inside the linear QP),
    and any lateral patch bounds around ``q_trajectory`` (``H, n``), returning ``(A (H, P_tcp, n), lb, ub)``.
    """
    surface = simulator.surface
    if surface is None:
        raise RuntimeError("Surface constraints requested on a system without an attached surface.")

    q_traj = np.asarray(q_trajectory, dtype=float)[:, : simulator.n]
    tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians = simulator.tcp_kinematics_along(q_traj)
    h, j_h = surface.compute_equality_constraint_and_jacobian(
        tcp_positions, tcp_rotations, tcp_pos_jacobians, tcp_z_jacobians
    )
    A_blocks: list[np.ndarray] = []
    lb_blocks: list[np.ndarray] = []
    ub_blocks: list[np.ndarray] = []
    if surface.has_standoff:
        a_standoff = j_h[:, 0, :]
        shift_standoff = np.einsum("hn,hn->h", a_standoff, q_traj) - h[:, 0]
        A_blocks.append(a_standoff[:, None, :])
        lb_blocks.append((-surface.surface_tolerance + shift_standoff)[:, None])
        ub_blocks.append((surface.surface_tolerance + shift_standoff)[:, None])
        tilt_indices = (1, 2)
    else:
        tilt_indices = (0, 1)

    tilt_bound = 2.0 * np.sin(0.5 * surface.max_tilt_angle) / np.sqrt(2.0)
    for idx in tilt_indices:
        a_t = j_h[:, idx, :]
        shift_t = np.einsum("hn,hn->h", a_t, q_traj) - h[:, idx]
        A_blocks.append((TILT_CONSTRAINT_SCALE * a_t)[:, None, :])
        lb_blocks.append((TILT_CONSTRAINT_SCALE * (-tilt_bound + shift_t))[:, None])
        ub_blocks.append((TILT_CONSTRAINT_SCALE * (tilt_bound + shift_t))[:, None])

    if surface.num_lateral_constraints > 0:
        a_lat, lb_lat, ub_lat = surface.linearize_lateral_constraints(tcp_positions, tcp_pos_jacobians, q_traj)
        A_blocks.append(a_lat)
        lb_blocks.append(lb_lat)
        ub_blocks.append(ub_lat)

    return (
        np.concatenate(A_blocks, axis=1),
        np.concatenate(lb_blocks, axis=1),
        np.concatenate(ub_blocks, axis=1),
    )


def linearize_surface_body_constraints(
    simulator: TripleIntegratorBase,
    q_trajectory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order Taylor linearization ``lb <= A q <= ub`` of arm-body surface clearances across ``H`` nodes.

    Linearizes the signed clearance of each of the ``S`` bounding spheres above ``simulator.surface`` around
    ``q_trajectory`` (``H, n``), returning ``(a_sph (H, S, n), lb_sph (H, S), ub_sph (H, S))`` with
    ``ub_sph = +inf``.
    """
    surface = simulator.surface
    if surface is None:
        raise RuntimeError("Surface constraints requested on a system without an attached surface.")

    q_traj = np.asarray(q_trajectory, dtype=float)[:, : simulator.n]
    horizon, n = q_traj.shape
    if not surface.has_body_clearance:
        return (
            np.zeros((horizon, 0, n), dtype=float),
            np.zeros((horizon, 0), dtype=float),
            np.zeros((horizon, 0), dtype=float),
        )
    sphere_centers, sphere_jacobians, sphere_radii = simulator.collision_spheres_along(q_traj)

    d_sph, n_sph = surface.compute_body_clearance_and_normal(sphere_centers)
    a_sph = np.einsum("hsc,hscn->hsn", n_sph, sphere_jacobians)
    lb_sph = (
        (np.asarray(sphere_radii, dtype=float)[None, :] + surface.sphere_margin)
        - d_sph
        + np.einsum("hsn,hn->hs", a_sph, q_traj)
    )
    ub_sph = np.full((horizon, sphere_centers.shape[1]), np.inf)
    return a_sph, lb_sph, ub_sph
