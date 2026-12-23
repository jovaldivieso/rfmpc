"""Batched Lawson-Hanson NNLS solver for strictly convex nonnegative quadratic programs."""

from __future__ import annotations

import torch

NNLS_KKT_TOL_FLOAT64 = 1e-10  # dual-residual stopping tolerance in float64
NNLS_KKT_TOL_FLOAT32 = 1e-5  # dual-residual stopping tolerance in float32
NNLS_BLOCKED_RESIDUAL_TOL_FLOAT64 = 1.5e-8  # ~sqrt(eps_f64) ceiling for accepting a skipped index's dual residual
NNLS_BLOCKED_RESIDUAL_TOL_FLOAT32 = 3.5e-4  # ~sqrt(eps_f32) ceiling for accepting a skipped index's dual residual
NNLS_ZERO_TOL_FLOAT64 = 1e-14  # relative threshold treating a passive multiplier as zero in float64
NNLS_ZERO_TOL_FLOAT32 = 1e-6  # relative threshold treating a passive multiplier as zero in float32
NNLS_MAX_OUTER_FACTOR = 10  # outer iteration cap multiplier relative to problem dimension k
NNLS_MIN_OUTER_ITERS = 16  # minimum outer iteration cap for small k


def solve_nonnegative_quadratic_program(
    s_mat: torch.Tensor,
    a_vec: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve the batched nonnegative quadratic program:
    ``mu* = argmin_{mu >= 0} 0.5 * mu^T S mu + a^T mu``
    (equivalently NNLS ``min_{mu >= 0} ||R mu + R^{-T} a||_2^2`` for ``S = R^T R``;
    Lawson & Hanson, *Solving Least Squares Problems*, SIAM, 1995, Ch. 23, Algorithm NNLS,
    normal-equation form).

    Inputs:
      - ``s_mat``: ``(*batch, k, k)`` symmetric positive-definite matrices (symmetrized internally);
      - ``a_vec``: ``(*batch, k)`` linear cost vectors;
      - ``valid_mask``: optional ``(*batch, k)`` boolean mask marking active coordinates (padded slots are
        fixed at ``mu = 0`` with ``S_ii = 1, a_i = 0``).

    Returns ``mu`` of shape ``(*batch, k)`` with ``mu >= 0`` and ``mu == 0`` on masked slots.

    Algorithm and stopping:
      1. Start from ``mu = 0`` and an empty passive set ``P``.
      2. Outer step: select the valid non-passive, non-skipped index maximizing the dual residual
         ``w = -(S mu + a)``.
      3. Inner solve: factor the masked passive subsystem (``S`` on ``P x P``, identity elsewhere) with
         ``torch.linalg.cholesky_ex`` and solve ``S_PP z_P = -a_P`` via ``torch.cholesky_solve``; if the newly
         added index produces a non-positive-definite factorization (``info != 0``) or ``z_j <= 0`` on the first
         inner solve, remove it from ``P`` and mark it ineligible until ``mu`` changes (nonzero ``info`` on later
         inner steps raises ``RuntimeError``).
      4. Backtracking: whenever some ``z_i <= 0`` for ``i in P``, step along ``mu + alpha (z - mu)`` to the
         minimal blocking ratio ``alpha = min mu_i / (mu_i - z_i)``, dropping every blocking index and any
         passive index with ``mu_step <= zero_tol * max(1, ||mu_in||_inf)`` so ``|P|`` strictly decreases.
      5. Termination: each batch item stops once all eligible residuals satisfy
         ``w_i <= tol * max(1, ||a||_inf)`` (``NNLS_KKT_TOL_FLOAT64`` or ``NNLS_KKT_TOL_FLOAT32``); skipped
         indices are accepted only if their residual is at most
         ``NNLS_BLOCKED_RESIDUAL_TOL_* * max(1, ||a||_inf)``, otherwise ``RuntimeError`` is raised.
      6. Iteration cap: raises ``RuntimeError`` if ``max(NNLS_MIN_OUTER_ITERS, NNLS_MAX_OUTER_FACTOR * k)``
         outer iterations are exceeded.
    """
    if a_vec.numel() == 0 or s_mat.shape[-1] == 0:
        return torch.zeros_like(a_vec)

    out_device, out_dtype = a_vec.device, a_vec.dtype
    on_mps = out_device.type == "mps"
    s_in = s_mat.detach().cpu() if on_mps else s_mat
    a_in = a_vec.detach().cpu() if on_mps else a_vec
    mask_in = None if valid_mask is None else (valid_mask.detach().cpu() if on_mps else valid_mask)

    orig_shape = a_in.shape
    k_dim = orig_shape[-1]
    batch_size = a_in.numel() // k_dim
    work_device = a_in.device

    s_flat = s_in.reshape(batch_size, k_dim, k_dim)
    a_flat = a_in.reshape(batch_size, k_dim)
    s_work = 0.5 * (s_flat + s_flat.transpose(-1, -2))
    if mask_in is None:
        valid = torch.ones((batch_size, k_dim), dtype=torch.bool, device=work_device)
    else:
        valid = mask_in.reshape(batch_size, k_dim).to(dtype=torch.bool, device=work_device)

    eye_k = torch.eye(k_dim, dtype=out_dtype, device=work_device)
    valid_2d = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    s_work = torch.where(valid_2d, s_work, eye_k)
    a_work = torch.where(valid, a_flat, torch.zeros_like(a_flat))

    base_kkt_tol = NNLS_KKT_TOL_FLOAT64 if out_dtype == torch.float64 else NNLS_KKT_TOL_FLOAT32
    blocked_base_tol = (
        NNLS_BLOCKED_RESIDUAL_TOL_FLOAT64 if out_dtype == torch.float64 else NNLS_BLOCKED_RESIDUAL_TOL_FLOAT32
    )
    zero_tol = NNLS_ZERO_TOL_FLOAT64 if out_dtype == torch.float64 else NNLS_ZERO_TOL_FLOAT32
    a_scale = a_work.abs().amax(dim=-1).clamp(min=1.0)
    row_tol = base_kkt_tol * a_scale
    blocked_tol_row = blocked_base_tol * a_scale
    max_outer = max(NNLS_MIN_OUTER_ITERS, NNLS_MAX_OUTER_FACTOR * k_dim)
    neg_inf = float("-inf")
    pos_inf = float("inf")

    mu_out = torch.zeros_like(a_work)
    active_idx = torch.arange(batch_size, device=work_device)
    s_cur, a_cur, valid_cur, tol_cur, blocked_tol_cur = s_work, a_work, valid, row_tol, blocked_tol_row
    passive = torch.zeros((batch_size, k_dim), dtype=torch.bool, device=work_device)
    blocked = torch.zeros((batch_size, k_dim), dtype=torch.bool, device=work_device)
    mu = torch.zeros_like(a_work)

    for _ in range(max_outer):
        dual_res = -(torch.matmul(s_cur, mu.unsqueeze(-1)).squeeze(-1) + a_cur)
        eligible = valid_cur & (~passive) & (~blocked)
        masked_res = torch.where(eligible, dual_res, torch.full_like(dual_res, neg_inf))
        max_res, best_j = masked_res.max(dim=-1)
        done = (~eligible.any(dim=-1)) | (max_res <= tol_cur)
        if bool(done.any()):
            blocked_done = blocked[done] & valid_cur[done]
            blocked_res_mat = torch.where(blocked_done, dual_res[done], torch.full_like(dual_res[done], neg_inf))
            blocked_max_res, blocked_worst_j = blocked_res_mat.max(dim=-1)
            bad_done = blocked_max_res > blocked_tol_cur[done]
            if bool(bad_done.any()):
                bad_pos = int(bad_done.nonzero(as_tuple=False)[0].item())
                done_rows = done.nonzero(as_tuple=False).squeeze(-1)
                row_cur = int(done_rows[bad_pos].item())
                batch_item = int(active_idx[row_cur].item())
                bad_j = int(blocked_worst_j[bad_pos].item())
                bad_res = float(blocked_max_res[bad_pos].item())
                bad_tol = float(blocked_tol_cur[row_cur].item())
                raise RuntimeError(
                    f"solve_nonnegative_quadratic_program: batch item {batch_item} skipped index {bad_j} "
                    f"(k={k_dim}) with dual residual {bad_res:.3e} > tolerance {bad_tol:.3e}; "
                    f"LICQ is likely violated (an active limit vector is nearly in the row space of J)"
                )
            mu_out[active_idx[done]] = mu[done]
        keep = ~done
        if not bool(keep.any()):
            result = mu_out.view(orig_shape)
            return result.to(device=out_device) if on_mps else result

        active_idx = active_idx[keep]
        s_cur = s_cur[keep]
        a_cur = a_cur[keep]
        valid_cur = valid_cur[keep]
        tol_cur = tol_cur[keep]
        blocked_tol_cur = blocked_tol_cur[keep]
        passive = passive[keep]
        blocked = blocked[keep]
        mu = mu[keep]
        added_j = best_j[keep]
        mu_before = mu.clone()
        passive.scatter_(1, added_j.unsqueeze(-1), True)

        inner_idx = torch.arange(active_idx.numel(), device=work_device)
        p_in = passive.clone()
        mu_in, s_in_sub, a_in_sub = mu, s_cur, a_cur
        for inner_step in range(k_dim + 1):
            p_2d = p_in.unsqueeze(-1) & p_in.unsqueeze(-2)
            s_p = torch.where(p_2d, s_in_sub, eye_k)
            rhs_p = torch.where(p_in, -a_in_sub, torch.zeros_like(a_in_sub))
            l_chol, info = torch.linalg.cholesky_ex(s_p)
            if inner_step > 0 and bool((info != 0).any()):
                raise RuntimeError("Non-positive-definite passive subsystem during NNLS backtracking")
            l_safe = torch.where((info == 0).view(-1, 1, 1), l_chol, eye_k)
            z = torch.cholesky_solve(rhs_p.unsqueeze(-1), l_safe).squeeze(-1)
            if inner_step == 0:
                z_added = z.gather(1, added_j.unsqueeze(-1)).squeeze(-1)
                reject_added = (info != 0) | (z_added <= 0.0)
                if bool(reject_added.any()):
                    rej = reject_added.nonzero(as_tuple=False).squeeze(-1)
                    passive[rej, added_j[rej]] = False
                    p_in[rej, added_j[rej]] = False
                    blocked[rej, added_j[rej]] = True
                    stay = ~reject_added
                    if not bool(stay.any()):
                        break
                    inner_idx = inner_idx[stay]
                    p_in = p_in[stay]
                    mu_in = mu_in[stay]
                    s_in_sub = s_in_sub[stay]
                    a_in_sub = a_in_sub[stay]
                    z = z[stay]

            nonpos = p_in & (z <= 0.0)
            accepted = ~nonpos.any(dim=-1)
            if bool(accepted.any()):
                acc_idx = inner_idx[accepted]
                z_acc = torch.where(p_in[accepted], z[accepted].clamp(min=0.0), torch.zeros_like(z[accepted]))
                passive[acc_idx] = p_in[accepted]
                mu[acc_idx] = z_acc

            rem = ~accepted
            if not bool(rem.any()):
                break

            inner_idx = inner_idx[rem]
            p_in = p_in[rem]
            mu_in = mu_in[rem]
            s_in_sub = s_in_sub[rem]
            a_in_sub = a_in_sub[rem]
            z_rem = z[rem]
            nonpos_rem = nonpos[rem]

            raw_denom = mu_in - z_rem
            pos_denom = nonpos_rem & (raw_denom > 0.0)
            safe_denom = torch.where(pos_denom, raw_denom, torch.ones_like(raw_denom))
            ratios = torch.where(
                nonpos_rem,
                torch.where(pos_denom, mu_in / safe_denom, torch.zeros_like(mu_in)),
                torch.full_like(mu_in, pos_inf),
            )
            alpha = ratios.amin(dim=-1, keepdim=True)
            mu_step = mu_in + alpha * (z_rem - mu_in)
            mu_scale = mu_in.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            drop = p_in & ((mu_step <= zero_tol * mu_scale) | (nonpos_rem & (ratios <= alpha)))
            p_in = p_in & (~drop)
            mu_in = torch.where(p_in, mu_step.clamp(min=0.0), torch.zeros_like(mu_in))

        mu_changed = (mu != mu_before).any(dim=-1)
        if bool(mu_changed.any()):
            blocked[mu_changed] = False

    raise RuntimeError(
        f"solve_nonnegative_quadratic_program did not converge within {max_outer} iterations "
        f"for {int(active_idx.numel())} batch item(s)"
    )
