"""C99 kernels for batched serial-chain TCP kinematics, bounding spheres, and CRBA inertia."""

from __future__ import annotations

import ctypes

import numpy as np

from systems.c_kernel_loader import load_c_kernel

_SERIAL_CHAIN_C_SOURCE = r"""
#include <math.h>
#include <stdlib.h>

#define MAX_JOINTS 16

static inline void advance_joint(
    double *pos,
    double *rot,
    const double *jt_r,
    const double *jt_t,
    double cq,
    double sq,
    int axis,
    double *axis_w_out
) {
    for (int i = 0; i < 3; ++i) {
        pos[i] += rot[3 * i + 0] * jt_t[0] + rot[3 * i + 1] * jt_t[1] + rot[3 * i + 2] * jt_t[2];
    }
    double r_tmp[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r_tmp[3 * i + j] = rot[3 * i + 0] * jt_r[0 + j]
                             + rot[3 * i + 1] * jt_r[3 + j]
                             + rot[3 * i + 2] * jt_r[6 + j];
        }
    }
    if (axis == 0) {
        for (int i = 0; i < 3; ++i) {
            double c1 = r_tmp[3 * i + 1], c2 = r_tmp[3 * i + 2];
            rot[3 * i + 0] = r_tmp[3 * i + 0];
            rot[3 * i + 1] = cq * c1 + sq * c2;
            rot[3 * i + 2] = -sq * c1 + cq * c2;
        }
    } else if (axis == 1) {
        for (int i = 0; i < 3; ++i) {
            double c0 = r_tmp[3 * i + 0], c2 = r_tmp[3 * i + 2];
            rot[3 * i + 0] = cq * c0 - sq * c2;
            rot[3 * i + 1] = r_tmp[3 * i + 1];
            rot[3 * i + 2] = sq * c0 + cq * c2;
        }
    } else {
        for (int i = 0; i < 3; ++i) {
            double c0 = r_tmp[3 * i + 0], c1 = r_tmp[3 * i + 1];
            rot[3 * i + 0] = cq * c0 + sq * c1;
            rot[3 * i + 1] = -sq * c0 + cq * c1;
            rot[3 * i + 2] = r_tmp[3 * i + 2];
        }
    }
    axis_w_out[0] = rot[axis];
    axis_w_out[1] = rot[3 + axis];
    axis_w_out[2] = rot[6 + axis];
}

static inline void cross3(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

void serial_chain_tcp_kinematics(
    int B,
    int n,
    const double *q,
    const double *jt_r,
    const double *jt_t,
    const double *tcp_r,
    const double *tcp_t,
    const int *axes,
    const int *idx_q,
    double *pos_out,
    double *rot_out,
    double *pos_jac_out,
    double *z_jac_out
) {
    double stack_buf[6 * MAX_JOINTS];
    double *ws = n <= MAX_JOINTS ? stack_buf : (double *)malloc((size_t)(6 * n) * sizeof(double));
    double *orig = ws;
    double *ax = ws + 3 * n;

    for (int b = 0; b < B; ++b) {
        const double *qb = q + b * n;
        double pos[3] = {0.0, 0.0, 0.0};
        double rot[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

        for (int j = 0; j < n; ++j) {
            double qv = qb[idx_q[j]];
            double ax_j[3];
            advance_joint(pos, rot, jt_r + 9 * j, jt_t + 3 * j, cos(qv), sin(qv), axes[j], ax_j);
            orig[3 * j + 0] = pos[0];
            orig[3 * j + 1] = pos[1];
            orig[3 * j + 2] = pos[2];
            ax[3 * j + 0] = ax_j[0];
            ax[3 * j + 1] = ax_j[1];
            ax[3 * j + 2] = ax_j[2];
        }

        double p_tcp[3];
        for (int i = 0; i < 3; ++i) {
            p_tcp[i] = pos[i] + rot[3 * i + 0] * tcp_t[0] + rot[3 * i + 1] * tcp_t[1] + rot[3 * i + 2] * tcp_t[2];
            pos_out[3 * b + i] = p_tcp[i];
        }
        double *rb = rot_out + 9 * b;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                rb[3 * i + j] = rot[3 * i + 0] * tcp_r[0 + j]
                              + rot[3 * i + 1] * tcp_r[3 + j]
                              + rot[3 * i + 2] * tcp_r[6 + j];
            }
        }
        double z_axis[3] = {rb[2], rb[5], rb[8]};
        double *jp = pos_jac_out + 3 * n * b;
        double *jz = z_jac_out + 3 * n * b;
        for (int j = 0; j < n; ++j) {
            double rel[3] = {p_tcp[0] - orig[3 * j + 0], p_tcp[1] - orig[3 * j + 1], p_tcp[2] - orig[3 * j + 2]};
            double cp[3], cz[3];
            cross3(ax + 3 * j, rel, cp);
            cross3(ax + 3 * j, z_axis, cz);
            jp[0 * n + j] = cp[0]; jp[1 * n + j] = cp[1]; jp[2 * n + j] = cp[2];
            jz[0 * n + j] = cz[0]; jz[1 * n + j] = cz[1]; jz[2 * n + j] = cz[2];
        }
    }

    if (ws != stack_buf) free(ws);
}

void serial_chain_spheres(
    int B,
    int n,
    int S,
    const double *q,
    const double *jt_r,
    const double *jt_t,
    const int *axes,
    const int *idx_q,
    const int *parent_idx,
    const double *local_centers,
    double *centers_out,
    double *jac_out,
    int compute_jac
) {
    double stack_buf[15 * MAX_JOINTS];
    double *ws = n <= MAX_JOINTS ? stack_buf : (double *)malloc((size_t)(15 * n) * sizeof(double));
    double *orig = ws;
    double *ax = ws + 3 * n;
    double *rots = ws + 6 * n;

    for (int b = 0; b < B; ++b) {
        const double *qb = q + b * n;
        double pos[3] = {0.0, 0.0, 0.0};
        double rot[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

        for (int j = 0; j < n; ++j) {
            double qv = qb[idx_q[j]];
            double ax_j[3];
            advance_joint(pos, rot, jt_r + 9 * j, jt_t + 3 * j, cos(qv), sin(qv), axes[j], ax_j);
            orig[3 * j + 0] = pos[0]; orig[3 * j + 1] = pos[1]; orig[3 * j + 2] = pos[2];
            ax[3 * j + 0] = ax_j[0]; ax[3 * j + 1] = ax_j[1]; ax[3 * j + 2] = ax_j[2];
            for (int m = 0; m < 9; ++m) rots[9 * j + m] = rot[m];
        }

        double *cb = centers_out + 3 * S * b;
        double *jb = compute_jac ? (jac_out + 3 * n * S * b) : NULL;
        for (int s = 0; s < S; ++s) {
            int p = parent_idx[s];
            const double *op = orig + 3 * p;
            const double *rp = rots + 9 * p;
            const double *lc = local_centers + 3 * s;
            double cs[3];
            for (int i = 0; i < 3; ++i) {
                cs[i] = op[i] + rp[3 * i + 0] * lc[0] + rp[3 * i + 1] * lc[1] + rp[3 * i + 2] * lc[2];
                cb[3 * s + i] = cs[i];
            }
            if (compute_jac) {
                double *js = jb + 3 * n * s;
                for (int j = 0; j <= p; ++j) {
                    double rel[3] = {cs[0] - orig[3 * j + 0], cs[1] - orig[3 * j + 1], cs[2] - orig[3 * j + 2]};
                    double cp[3];
                    cross3(ax + 3 * j, rel, cp);
                    js[0 * n + j] = cp[0]; js[1 * n + j] = cp[1]; js[2 * n + j] = cp[2];
                }
                for (int j = p + 1; j < n; ++j) {
                    js[0 * n + j] = 0.0; js[1 * n + j] = 0.0; js[2 * n + j] = 0.0;
                }
            }
        }
    }

    if (ws != stack_buf) free(ws);
}

void serial_chain_mass_matrix(
    int B,
    int n,
    const double *q,
    const double *jt_r,
    const double *jt_t,
    const int *axes,
    const int *idx_q,
    const double *masses,
    const double *levers,
    const double *inertias,
    const double *armature,
    double *m_out
) {
    double stack_buf[21 * MAX_JOINTS];
    double *ws = n <= MAX_JOINTS ? stack_buf : (double *)malloc((size_t)(21 * n) * sizeof(double));
    double *orig = ws;
    double *ax = ws + 3 * n;
    double *coms = ws + 6 * n;
    double *rots = ws + 9 * n;
    double *jv = ws + 18 * n;

    for (int b = 0; b < B; ++b) {
        const double *qb = q + b * n;
        double pos[3] = {0.0, 0.0, 0.0};
        double rot[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

        for (int j = 0; j < n; ++j) {
            double qv = qb[idx_q[j]];
            double ax_j[3];
            advance_joint(pos, rot, jt_r + 9 * j, jt_t + 3 * j, cos(qv), sin(qv), axes[j], ax_j);
            orig[3 * j + 0] = pos[0]; orig[3 * j + 1] = pos[1]; orig[3 * j + 2] = pos[2];
            ax[3 * j + 0] = ax_j[0]; ax[3 * j + 1] = ax_j[1]; ax[3 * j + 2] = ax_j[2];
            const double *lv = levers + 3 * j;
            for (int i = 0; i < 3; ++i) {
                coms[3 * j + i] = pos[i] + rot[3 * i + 0] * lv[0] + rot[3 * i + 1] * lv[1] + rot[3 * i + 2] * lv[2];
            }
            for (int m = 0; m < 9; ++m) rots[9 * j + m] = rot[m];
        }

        double *mb = m_out + n * n * b;
        for (int idx = 0; idx < n * n; ++idx) mb[idx] = 0.0;

        for (int j = 0; j < n; ++j) {
            const double mj = masses[j];
            const double *cj = coms + 3 * j;
            const double *rj = rots + 9 * j;
            const double *ij = inertias + 9 * j;
            double ir[9], iw[9];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    ir[3 * r + c] = ij[3 * r + 0] * rj[3 * c + 0]
                                  + ij[3 * r + 1] * rj[3 * c + 1]
                                  + ij[3 * r + 2] * rj[3 * c + 2];
                }
            }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    iw[3 * r + c] = rj[3 * r + 0] * ir[0 + c]
                                  + rj[3 * r + 1] * ir[3 + c]
                                  + rj[3 * r + 2] * ir[6 + c];
                }
            }

            double iw_w[3 * MAX_JOINTS];
            double *iw_buf = n <= MAX_JOINTS ? iw_w : (double *)malloc((size_t)(3 * n) * sizeof(double));
            for (int k = 0; k <= j; ++k) {
                double rel[3] = {cj[0] - orig[3 * k + 0], cj[1] - orig[3 * k + 1], cj[2] - orig[3 * k + 2]};
                cross3(ax + 3 * k, rel, jv + 3 * k);
                const double *ak = ax + 3 * k;
                iw_buf[3 * k + 0] = iw[0] * ak[0] + iw[1] * ak[1] + iw[2] * ak[2];
                iw_buf[3 * k + 1] = iw[3] * ak[0] + iw[4] * ak[1] + iw[5] * ak[2];
                iw_buf[3 * k + 2] = iw[6] * ak[0] + iw[7] * ak[1] + iw[8] * ak[2];
            }
            for (int k = 0; k <= j; ++k) {
                const double *jvk = jv + 3 * k;
                const double *ak = ax + 3 * k;
                for (int l = k; l <= j; ++l) {
                    const double *jvl = jv + 3 * l;
                    const double *iwl = iw_buf + 3 * l;
                    double lin = jvk[0] * jvl[0] + jvk[1] * jvl[1] + jvk[2] * jvl[2];
                    double ang = ak[0] * iwl[0] + ak[1] * iwl[1] + ak[2] * iwl[2];
                    mb[k * n + l] += mj * lin + ang;
                }
            }
            if (iw_buf != iw_w) free(iw_buf);
        }

        for (int k = 0; k < n; ++k) {
            mb[k * n + k] += armature[k];
            for (int l = k + 1; l < n; ++l) {
                mb[l * n + k] = mb[k * n + l];
            }
        }
    }

    if (ws != stack_buf) free(ws);
}
"""


def _load_serial_chain_lib() -> ctypes.CDLL | None:
    lib = load_c_kernel("serial_chain", _SERIAL_CHAIN_C_SOURCE)
    if lib is None:
        return None
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    lib.serial_chain_tcp_kinematics.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.serial_chain_tcp_kinematics.restype = None
    lib.serial_chain_spheres.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_ip, c_ip, c_ip, c_dp, c_dp, c_dp, ctypes.c_int,
    ]
    lib.serial_chain_spheres.restype = None
    lib.serial_chain_mass_matrix.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.serial_chain_mass_matrix.restype = None
    return lib


def eval_serial_chain_tcp_kinematics(
    q: np.ndarray,
    jt_r: np.ndarray,
    jt_t: np.ndarray,
    tcp_r: np.ndarray,
    tcp_t: np.ndarray,
    axes: np.ndarray,
    idx_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute batched TCP positions, rotations, and geometric Jacobians in C99."""
    lib = _load_serial_chain_lib()
    if lib is None:
        return None
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    prefix = q_arr.shape[:-1]
    n = int(q_arr.shape[-1])
    b = int(np.prod(prefix)) if prefix else 1
    pos = np.empty((b, 3), dtype=np.float64)
    rot = np.empty((b, 3, 3), dtype=np.float64)
    pos_jac = np.empty((b, 3, n), dtype=np.float64)
    z_jac = np.empty((b, 3, n), dtype=np.float64)
    if b > 0:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        lib.serial_chain_tcp_kinematics(
            b,
            n,
            q_arr.ctypes.data_as(c_dp),
            jt_r.ctypes.data_as(c_dp),
            jt_t.ctypes.data_as(c_dp),
            tcp_r.ctypes.data_as(c_dp),
            tcp_t.ctypes.data_as(c_dp),
            axes.ctypes.data_as(c_ip),
            idx_q.ctypes.data_as(c_ip),
            pos.ctypes.data_as(c_dp),
            rot.ctypes.data_as(c_dp),
            pos_jac.ctypes.data_as(c_dp),
            z_jac.ctypes.data_as(c_dp),
        )
    return (
        pos.reshape(*prefix, 3),
        rot.reshape(*prefix, 3, 3),
        pos_jac.reshape(*prefix, 3, n),
        z_jac.reshape(*prefix, 3, n),
    )


def eval_serial_chain_spheres(
    q: np.ndarray,
    jt_r: np.ndarray,
    jt_t: np.ndarray,
    axes: np.ndarray,
    idx_q: np.ndarray,
    parent_idx: np.ndarray,
    local_centers: np.ndarray,
    *,
    with_jacobian: bool,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Compute batched collision sphere centers (and optionally positional Jacobians) in C99."""
    lib = _load_serial_chain_lib()
    if lib is None:
        return None
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    b, n = int(q_arr.shape[0]), int(q_arr.shape[1])
    s = int(len(parent_idx))
    centers = np.empty((b, s, 3), dtype=np.float64)
    jac = np.empty((b, s, 3, n), dtype=np.float64) if with_jacobian else np.empty(1, dtype=np.float64)
    if b > 0 and s > 0:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        lib.serial_chain_spheres(
            b,
            n,
            s,
            q_arr.ctypes.data_as(c_dp),
            jt_r.ctypes.data_as(c_dp),
            jt_t.ctypes.data_as(c_dp),
            axes.ctypes.data_as(c_ip),
            idx_q.ctypes.data_as(c_ip),
            parent_idx.ctypes.data_as(c_ip),
            local_centers.ctypes.data_as(c_dp),
            centers.ctypes.data_as(c_dp),
            jac.ctypes.data_as(c_dp),
            int(with_jacobian),
        )
    return centers, (jac if with_jacobian else None)


def eval_serial_chain_mass_matrix(
    q: np.ndarray,
    jt_r: np.ndarray,
    jt_t: np.ndarray,
    axes: np.ndarray,
    idx_q: np.ndarray,
    masses: np.ndarray,
    levers: np.ndarray,
    inertias: np.ndarray,
    armature: np.ndarray,
) -> np.ndarray | None:
    """Compute batched CRBA joint-space inertia matrix ``M(q)`` in C99."""
    lib = _load_serial_chain_lib()
    if lib is None:
        return None
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    prefix = q_arr.shape[:-1]
    n = int(q_arr.shape[-1])
    b = int(np.prod(prefix)) if prefix else 1
    m_out = np.empty((b, n, n), dtype=np.float64)
    if b > 0:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        lib.serial_chain_mass_matrix(
            b,
            n,
            q_arr.ctypes.data_as(c_dp),
            jt_r.ctypes.data_as(c_dp),
            jt_t.ctypes.data_as(c_dp),
            axes.ctypes.data_as(c_ip),
            idx_q.ctypes.data_as(c_ip),
            masses.ctypes.data_as(c_dp),
            levers.ctypes.data_as(c_dp),
            inertias.ctypes.data_as(c_dp),
            armature.ctypes.data_as(c_dp),
            m_out.ctypes.data_as(c_dp),
        )
    return m_out.reshape(*prefix, n, n)
