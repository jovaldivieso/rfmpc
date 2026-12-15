"""C99 kernel wrappers for superellipsoid ``SinkSurface`` constraints, Jacobians, and body clearances."""

from __future__ import annotations

import ctypes

import numpy as np

from systems.c_kernel_loader import load_c_kernel

_SINK_C_SOURCE = r"""
#include <math.h>

#define NEWTON_ITERS 12
#define NEWTON_TOL 1e-13
#define NEWTON_HESSIAN_FLOOR 1e-2
#define NEWTON_STEP_FLOOR 1e-12
#define RAY_NORM_FLOOR 1e-6
#define NORMAL_FLOOR 1e-12
#define HEMI_EPS 1e-8
#define PT_DENOM_FLOOR 1e-6

static inline double ray_norm3(const double *rel, const double *radii, double p) {
    double s = pow(fabs(rel[0] / radii[0]), p)
             + pow(fabs(rel[1] / radii[1]), p)
             + pow(fabs(rel[2] / radii[2]), p);
    return pow(s, 1.0 / p);
}

static inline void grad_curv_nd(
    int dim, const double *y, const double *center, const double *radii, double p, double *g, double *D
) {
    for (int i = 0; i < dim; ++i) {
        double r = radii[i], u = (y[i] - center[i]) / r;
        double a = (p == 2.0) ? 1.0 : ((p == 4.0) ? u * u : pow(fabs(u), p - 2.0));
        g[i] = a * u / r;
        D[i] = (p - 1.0) * a / (r * r);
    }
}

static inline void closest_point_nd(
    int dim, const double *x, const double *center, const double *radii, const double *initial,
    double p, double max_newton_step, double *y_out, double *g_out, double *D_out,
    double *lam_out, double *g_norm_out
) {
    double y[3], g[3], D[3], inv_w[3], r_y[3], gw[3], d_y[3];
    for (int i = 0; i < dim; ++i) y[i] = initial[i];

    grad_curv_nd(dim, y, center, radii, p, g, D);
    double dot_yg = 0.0, gg = 0.0;
    for (int i = 0; i < dim; ++i) {
        dot_yg += (y[i] - x[i]) * g[i];
        gg += g[i] * g[i];
    }
    if (gg < NEWTON_STEP_FLOOR) gg = NEWTON_STEP_FLOOR;
    double lam = -dot_yg / gg;

    for (int it = 0; it < NEWTON_ITERS; ++it) {
        grad_curv_nd(dim, y, center, radii, p, g, D);
        double gyc = 0.0;
        for (int i = 0; i < dim; ++i) gyc += g[i] * (y[i] - center[i]);
        double f_val = (gyc - 1.0) / p;

        double gw_ry = 0.0, g_gw = 0.0;
        for (int i = 0; i < dim; ++i) {
            double w = 1.0 + lam * D[i];
            if (w < NEWTON_HESSIAN_FLOOR) w = NEWTON_HESSIAN_FLOOR;
            inv_w[i] = 1.0 / w;
            r_y[i] = (y[i] - x[i]) + lam * g[i];
            gw[i] = g[i] * inv_w[i];
            gw_ry += gw[i] * r_y[i];
            g_gw += g[i] * gw[i];
        }
        if (g_gw < NEWTON_STEP_FLOOR) g_gw = NEWTON_STEP_FLOOR;
        double d_lam = (f_val - gw_ry) / g_gw;

        double raw_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            d_y[i] = -(r_y[i] + g[i] * d_lam) * inv_w[i];
            raw_sq += d_y[i] * d_y[i];
        }
        double raw_norm = sqrt(raw_sq);
        double denom = raw_norm > NEWTON_STEP_FLOOR ? raw_norm : NEWTON_STEP_FLOOR;
        double scale = max_newton_step / denom;
        if (scale > 1.0) scale = 1.0;

        for (int i = 0; i < dim; ++i) y[i] += d_y[i] * scale;
        lam += d_lam * scale;

        if (raw_norm < NEWTON_TOL && fabs(f_val) < NEWTON_TOL) break;
    }

    grad_curv_nd(dim, y, center, radii, p, g, D);
    double g_norm_sq = 0.0, dot_final = 0.0;
    for (int i = 0; i < dim; ++i) {
        g_norm_sq += g[i] * g[i];
        dot_final += (y[i] - x[i]) * g[i];
    }
    if (g_norm_sq < NEWTON_STEP_FLOOR) g_norm_sq = NEWTON_STEP_FLOOR;
    *lam_out = -dot_final / g_norm_sq;
    *g_norm_out = sqrt(g_norm_sq);
    for (int i = 0; i < dim; ++i) { y_out[i] = y[i]; g_out[i] = g[i]; D_out[i] = D[i]; }
}

static inline void closest_basin_point(
    const double *pt, const double *center, const double *radii, double p, double max_newton_step,
    double *y_out, double *g_out, double *D_out, double *lam_out, double *g_norm_out
) {
    double rel[3], radial[3];
    for (int i = 0; i < 3; ++i) rel[i] = pt[i] - center[i];
    double rho = ray_norm3(rel, radii, p);
    if (rho > RAY_NORM_FLOOR) {
        for (int i = 0; i < 3; ++i) radial[i] = center[i] + rel[i] / rho;
    } else {
        radial[0] = center[0]; radial[1] = center[1]; radial[2] = center[2] - radii[2];
    }

    double u[3], powers[3];
    double psum = 0.0;
    for (int i = 0; i < 3; ++i) {
        u[i] = rel[i] / radii[i];
        powers[i] = pow(fabs(u[i]), p);
        psum += powers[i];
    }
    double gd[3], gu[3];
    for (int i = 0; i < 3; ++i) {
        double rem = 1.0 - (psum - powers[i]);
        double reach = rem > 0.0 ? pow(rem, 1.0 / p) : 0.0;
        gd[i] = radii[i] * (reach + u[i]);
        gu[i] = radii[i] * (reach - u[i]);
    }
    int best_idx = 0;
    double best_gap = gd[0];
    for (int i = 1; i < 3; ++i) {
        if (gd[i] < best_gap) { best_gap = gd[i]; best_idx = i; }
    }
    for (int i = 0; i < 3; ++i) {
        if (gu[i] < best_gap) { best_gap = gu[i]; best_idx = 3 + i; }
    }
    double axis[3] = {pt[0], pt[1], pt[2]};
    if (best_idx < 3) axis[best_idx] -= gd[best_idx];
    else axis[best_idx - 3] += gu[best_idx - 3];

    double d_ax = 0.0, d_rad = 0.0;
    for (int i = 0; i < 3; ++i) {
        double da = axis[i] - pt[i];
        double dr = radial[i] - pt[i];
        d_ax += da * da;
        d_rad += dr * dr;
    }
    const double *init = (rho < 1.0 && d_ax < d_rad) ? axis : radial;
    closest_point_nd(3, pt, center, radii, init, p, max_newton_step, y_out, g_out, D_out, lam_out, g_norm_out);
}

void sink_equality_constraint_and_jacobian(
    int n_pts, int n_joints, const double *tcp_pos, const double *tcp_rot,
    const double *pos_jac, const double *z_jac, const double *center, const double *radii,
    double p, double standoff, double *h_out, double *j_out
) {
    double rmin = radii[0] < radii[1] ? radii[0] : radii[1];
    if (radii[2] < rmin) rmin = radii[2];
    double max_step = 0.5 * rmin;

    for (int idx = 0; idx < n_pts; ++idx) {
        const double *pt = tcp_pos + 3 * idx;
        const double *R = tcp_rot + 9 * idx;
        const double *Jp = pos_jac + 3 * n_joints * idx;
        const double *Jz = z_jac + 3 * n_joints * idx;
        double *ho = h_out + 3 * idx;
        double *jo = j_out + 3 * n_joints * idx;

        double y[3], g[3], D[3], lam, g_norm;
        closest_basin_point(pt, center, radii, p, max_step, y, g, D, &lam, &g_norm);

        double n[3];
        double dist = 0.0;
        for (int i = 0; i < 3; ++i) {
            n[i] = -g[i] / g_norm;
            dist += (pt[i] - y[i]) * n[i];
        }

        double inv_w[3], gw[3], denom = 0.0;
        for (int i = 0; i < 3; ++i) {
            double w = 1.0 + lam * D[i];
            if (w < NEWTON_HESSIAN_FLOOR) w = NEWTON_HESSIAN_FLOOR;
            inv_w[i] = 1.0 / w;
            gw[i] = g[i] * inv_w[i];
            denom += g[i] * gw[i];
        }
        if (denom < NEWTON_STEP_FLOOR) denom = NEWTON_STEP_FLOOR;

        double shape[9], dy_dx[9], dn_dy[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                dy_dx[3 * i + j] = (i == j ? inv_w[i] : 0.0) - (gw[i] * gw[j]) / denom;
                dn_dy[3 * i + j] = -((i == j ? 1.0 : 0.0) - n[i] * n[j]) * (D[j] / g_norm);
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                shape[3 * i + j] = dn_dy[3 * i + 0] * dy_dx[0 + j]
                                 + dn_dy[3 * i + 1] * dy_dx[3 + j]
                                 + dn_dy[3 * i + 2] * dy_dx[6 + j];
            }
        }

        double z_tcp[3] = {R[2], R[5], R[8]};
        double a_pole[3] = {0.0, 0.0, n[2] >= 0.0 ? 1.0 : -1.0};

        ho[0] = dist - standoff;
        for (int k = 0; k < n_joints; ++k) {
            jo[k] = n[0] * Jp[k] + n[1] * Jp[n_joints + k] + n[2] * Jp[2 * n_joints + k];
        }

        double s = 1.0 + (n[0] * a_pole[0] + n[1] * a_pole[1] + n[2] * a_pole[2]);
        if (s < PT_DENOM_FLOOR) s = PT_DENOM_FLOOR;
        double beta = (a_pole[0] + n[0]) * z_tcp[0] + (a_pole[1] + n[1]) * z_tcp[1] + (a_pole[2] + n[2]) * z_tcp[2];
        double nz = n[0] * z_tcp[0] + n[1] * z_tcp[1] + n[2] * z_tcp[2];
        double half_omnz = 0.5 * (1.0 - nz);
        if (half_omnz < 0.0) half_omnz = 0.0;
        double phi_sq = half_omnz + HEMI_EPS;
        double phi = sqrt(phi_sq);

        for (int comp = 0; comp < 2; ++comp) {
            double alpha = n[comp];
            double t_w[3];
            for (int i = 0; i < 3; ++i) {
                double wi = (i == comp) ? 1.0 : 0.0;
                t_w[i] = wi - (alpha / s) * (a_pole[i] + n[i]);
            }
            double h_w = (t_w[0] * z_tcp[0] + t_w[1] * z_tcp[1] + t_w[2] * z_tcp[2]) / phi;
            ho[1 + comp] = h_w;

            double coeff = h_w / (4.0 * phi_sq);
            double dh_dz[3], dh_dn[3], g_w[3];
            for (int i = 0; i < 3; ++i) {
                double wi = (i == comp) ? 1.0 : 0.0;
                double v_wi = -(beta / s) * wi - (alpha / s) * z_tcp[i] + (alpha * beta / (s * s)) * a_pole[i];
                dh_dz[i] = t_w[i] / phi + coeff * n[i];
                dh_dn[i] = v_wi / phi + coeff * z_tcp[i];
            }
            for (int j = 0; j < 3; ++j) {
                g_w[j] = dh_dn[0] * shape[j] + dh_dn[1] * shape[3 + j] + dh_dn[2] * shape[6 + j];
            }
            double *j_row = jo + (1 + comp) * n_joints;
            for (int k = 0; k < n_joints; ++k) {
                j_row[k] = (dh_dz[0] * Jz[k] + dh_dz[1] * Jz[n_joints + k] + dh_dz[2] * Jz[2 * n_joints + k])
                         + (g_w[0] * Jp[k] + g_w[1] * Jp[n_joints + k] + g_w[2] * Jp[2 * n_joints + k]);
            }
        }
    }
}

void sink_body_clearance_and_normal(
    int n_pts, const double *pts, const double *center, const double *radii,
    double p, double wall_thickness, int has_cutoff, const double *cutoff_dist,
    double *clr_out, double *norm_out
) {
    double rmin = radii[0] < radii[1] ? radii[0] : radii[1];
    if (radii[2] < rmin) rmin = radii[2];
    double max_step = 0.5 * rmin;

    double aabb_lo[3] = {
        center[0] - radii[0] - wall_thickness,
        center[1] - radii[1] - wall_thickness,
        center[2] - radii[2] - wall_thickness,
    };
    double aabb_hi[3] = {
        center[0] + radii[0] + wall_thickness,
        center[1] + radii[1] + wall_thickness,
        center[2],
    };

    for (int idx = 0; idx < n_pts; ++idx) {
        const double *pt = pts + 3 * idx;
        double *no = norm_out + 3 * idx;

        if (has_cutoff) {
            double delta[3];
            for (int i = 0; i < 3; ++i) {
                double hi_d = pt[i] > aabb_hi[i] ? (pt[i] - aabb_hi[i]) : 0.0;
                double lo_d = aabb_lo[i] > pt[i] ? (aabb_lo[i] - pt[i]) : 0.0;
                delta[i] = hi_d - lo_d;
            }
            double d_aabb = sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
            if (d_aabb > cutoff_dist[idx]) {
                clr_out[idx] = d_aabb;
                double denom = d_aabb > NORMAL_FLOOR ? d_aabb : NORMAL_FLOOR;
                no[0] = delta[0] / denom;
                no[1] = delta[1] / denom;
                no[2] = delta[2] / denom;
                continue;
            }
        }

        if (pt[2] <= center[2]) {
            double y[3], g[3], D[3], lam, g_norm;
            closest_basin_point(pt, center, radii, p, max_step, y, g, D, &lam, &g_norm);
            double n_in[3];
            double d_in = 0.0;
            for (int i = 0; i < 3; ++i) {
                n_in[i] = -g[i] / g_norm;
                d_in += (pt[i] - y[i]) * n_in[i];
            }
            double d_out = -d_in;
            if (d_out > 0.5 * wall_thickness) {
                clr_out[idx] = d_out - wall_thickness;
                no[0] = -n_in[0]; no[1] = -n_in[1]; no[2] = -n_in[2];
            } else {
                clr_out[idx] = d_in;
                no[0] = n_in[0]; no[1] = n_in[1]; no[2] = n_in[2];
            }
        } else {
            double rel_xy[2] = {pt[0] - center[0], pt[1] - center[1]};
            double rho_xy = pow(pow(fabs(rel_xy[0] / radii[0]), p) + pow(fabs(rel_xy[1] / radii[1]), p), 1.0 / p);
            double init_xy[2];
            if (rho_xy > RAY_NORM_FLOOR) {
                init_xy[0] = center[0] + rel_xy[0] / rho_xy;
                init_xy[1] = center[1] + rel_xy[1] / rho_xy;
            } else {
                init_xy[0] = center[0] + radii[0];
                init_xy[1] = center[1];
            }
            double y_rim_xy[2], g2[2], D2[2], lam2, gnorm2;
            closest_point_nd(2, pt, center, radii, init_xy, p, max_step, y_rim_xy, g2, D2, &lam2, &gnorm2);
            double e_out[2] = {g2[0] / gnorm2, g2[1] / gnorm2};
            double s_xy = (pt[0] - y_rim_xy[0]) * e_out[0] + (pt[1] - y_rim_xy[1]) * e_out[1];
            double s_clip = s_xy < 0.0 ? 0.0 : (s_xy > wall_thickness ? wall_thickness : s_xy);
            double y_rim[3] = {y_rim_xy[0] + s_clip * e_out[0], y_rim_xy[1] + s_clip * e_out[1], center[2]};
            double nearest[3] = {y_rim[0], y_rim[1], y_rim[2]};

            if (s_xy < 0.0) {
                double rem_xy = 1.0 - (pow(fabs(rel_xy[0] / radii[0]), p) + pow(fabs(rel_xy[1] / radii[1]), p));
                double depth = rem_xy > 0.0 ? pow(rem_xy, 1.0 / p) : 0.0;
                double below[3] = {pt[0], pt[1], center[2] - radii[2] * depth};
                double yf[3], gf[3], Df[3], lamf, gnf;
                closest_point_nd(3, pt, center, radii, below, p, max_step, yf, gf, Df, &lamf, &gnf);
                double rrel[3] = {yf[0] - center[0], yf[1] - center[1], yf[2] - center[2]};
                int on_basin = (yf[2] <= center[2]) && (fabs(ray_norm3(rrel, radii, p) - 1.0) < 1e-6);
                double d_yf = 0.0, d_bel = 0.0;
                for (int i = 0; i < 3; ++i) {
                    double df = pt[i] - yf[i], db = pt[i] - below[i];
                    d_yf += df * df;
                    d_bel += db * db;
                }
                double y_floor[3];
                if (on_basin && sqrt(d_yf) < sqrt(d_bel)) {
                    y_floor[0] = yf[0]; y_floor[1] = yf[1]; y_floor[2] = yf[2];
                } else {
                    y_floor[0] = below[0]; y_floor[1] = below[1]; y_floor[2] = below[2];
                }
                double dist_f = 0.0, dist_r = 0.0;
                for (int i = 0; i < 3; ++i) {
                    double df = pt[i] - y_floor[i], dr = pt[i] - y_rim[i];
                    dist_f += df * df;
                    dist_r += dr * dr;
                }
                if (sqrt(dist_f) < sqrt(dist_r)) {
                    nearest[0] = y_floor[0]; nearest[1] = y_floor[1]; nearest[2] = y_floor[2];
                }
            }

            double diff[3];
            double dsq = 0.0;
            for (int i = 0; i < 3; ++i) {
                diff[i] = pt[i] - nearest[i];
                dsq += diff[i] * diff[i];
            }
            double dist = sqrt(dsq);
            double denom = dist > NORMAL_FLOOR ? dist : NORMAL_FLOOR;
            clr_out[idx] = dist;
            no[0] = diff[0] / denom;
            no[1] = diff[1] / denom;
            no[2] = diff[2] / denom;
        }
    }
}
"""


def _load_sink_lib() -> ctypes.CDLL | None:
    lib = load_c_kernel("sink_surface", _SINK_C_SOURCE)
    if lib is None:
        return None
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.sink_equality_constraint_and_jacobian.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, c_dp, c_dp,
    ]
    lib.sink_equality_constraint_and_jacobian.restype = None
    lib.sink_body_clearance_and_normal.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_dp, c_dp, c_dp,
    ]
    lib.sink_body_clearance_and_normal.restype = None
    return lib


def is_sink_kernel_available() -> bool:
    """True when the compiled C99 sink surface kernel library is available."""
    return _load_sink_lib() is not None


def eval_sink_equality_constraint_and_jacobian(
    tcp_positions: np.ndarray,
    tcp_rotations: np.ndarray,
    tcp_pos_jacobians: np.ndarray,
    tcp_z_jacobians: np.ndarray,
    center: np.ndarray,
    radii: np.ndarray,
    exponent: float,
    standoff_distance: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate two-chart sink surface residual ``h (..., 3)`` and Jacobian ``J (..., 3, n)`` in C99."""
    lib = _load_sink_lib()
    if lib is None:
        return None
    pos = np.ascontiguousarray(tcp_positions, dtype=np.float64)
    rot = np.ascontiguousarray(tcp_rotations, dtype=np.float64)
    j_pos = np.ascontiguousarray(tcp_pos_jacobians, dtype=np.float64)
    j_z = np.ascontiguousarray(tcp_z_jacobians, dtype=np.float64)
    cen = np.ascontiguousarray(center, dtype=np.float64)
    rad = np.ascontiguousarray(radii, dtype=np.float64)

    batch_shape = pos.shape[:-1]
    n_joints = int(j_pos.shape[-1])
    n_pts = int(np.prod(batch_shape)) if batch_shape else 1
    h_out = np.empty((n_pts, 3), dtype=np.float64)
    j_out = np.empty((n_pts, 3, n_joints), dtype=np.float64)
    if n_pts > 0:
        c_dp = ctypes.POINTER(ctypes.c_double)
        lib.sink_equality_constraint_and_jacobian(
            n_pts, n_joints, pos.ctypes.data_as(c_dp), rot.ctypes.data_as(c_dp),
            j_pos.ctypes.data_as(c_dp), j_z.ctypes.data_as(c_dp), cen.ctypes.data_as(c_dp),
            rad.ctypes.data_as(c_dp), float(exponent), float(standoff_distance),
            h_out.ctypes.data_as(c_dp), j_out.ctypes.data_as(c_dp),
        )
    return h_out.reshape(*batch_shape, 3), j_out.reshape(*batch_shape, 3, n_joints)


def eval_sink_body_clearance_and_normal(
    sphere_centers: np.ndarray,
    center: np.ndarray,
    radii: np.ndarray,
    exponent: float,
    wall_thickness: float,
    cutoff_distance: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate open-top ceramic sink body clearance ``(...,)`` and outward normal ``(..., 3)`` in C99."""
    lib = _load_sink_lib()
    if lib is None:
        return None
    pts = np.ascontiguousarray(sphere_centers, dtype=np.float64)
    cen = np.ascontiguousarray(center, dtype=np.float64)
    rad = np.ascontiguousarray(radii, dtype=np.float64)
    batch_shape = pts.shape[:-1]
    n_pts = int(np.prod(batch_shape)) if batch_shape else 1

    clr_out, norm_out = np.empty(n_pts, dtype=np.float64), np.empty((n_pts, 3), dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    has_cutoff = int(cutoff_distance is not None)
    cutoff_arr = (
        np.ascontiguousarray(np.broadcast_to(np.asarray(cutoff_distance, dtype=np.float64), batch_shape), dtype=np.float64)
        if cutoff_distance is not None
        else np.empty(1, dtype=np.float64)
    )
    if n_pts > 0:
        lib.sink_body_clearance_and_normal(
            n_pts, pts.ctypes.data_as(c_dp), cen.ctypes.data_as(c_dp), rad.ctypes.data_as(c_dp),
            float(exponent), float(wall_thickness), has_cutoff, cutoff_arr.ctypes.data_as(c_dp),
            clr_out.ctypes.data_as(c_dp), norm_out.ctypes.data_as(c_dp),
        )
    return clr_out.reshape(batch_shape), norm_out.reshape(*batch_shape, 3)
