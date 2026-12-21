#!/usr/bin/env python3
"""
Wave 19 Agent 6: Diagnostic script to pinpoint the core B_u ~ 1e-4 floor
in the covariant 4D Kruskal Markov-Mukhanov PDE.
"""
import math
import sys
import numpy as np

sys.path.insert(0, "/working_dir/c_37d7fd3d39dc4fd0")
from wave18_cov_bianchi_solver import (
    hawking_flux_F, backscattering_shape, make_backscatter_amp,
    integrate_u0_initial_data, _nonuniform_du, _nonuniform_duu
)


def run_diagnostic(N_v=200, du_tilde_0=0.16, max_rows=500, tol=1e-10, max_iter=12):
    v_max = 50.0
    r0, amp, v_c, w = 8.0, 0.18, 3.0, 1.2
    K_crit, beta_LC = 10.0, 2.0
    alpha_H, M_scale, M_cut = 3e-2, 0.5, 0.05
    v_on, dv_on = 8.0, 2.0
    eta_back = 0.15
    u_c_back, w_back, u_on_back, du_on_back, u_max_back_int = 2.5, 0.8, 1.2, 0.25, 7.0
    ode_sub = 32
    c_rate_limit_phys = 6.25
    r_floor, r_ceil, sigma_clip = 1e-4, 1e4, 40.0

    dv = v_max / (N_v - 1)
    v_arr = np.linspace(0.0, v_max, N_v)
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)

    ref_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, 0.0, 3.0, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    M_0_ref = ref_data["M_0"]
    u0_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    r_init = u0_data["r_init"]
    F_H_arr = u0_data["F_H_arr"]
    E_rad_exact = u0_data["E_rad_exact_int"]
    E_back_target = float(eta_back * E_rad_exact) if (eta_back > 0.0 and E_rad_exact > 0.0) else 0.0
    A_back = make_backscatter_amp(
        E_back_target, u_c_back=u_c_back, w_back=w_back,
        u_on=u_on_back, du_on=du_on_back, u_max_int=u_max_back_int,
    )
    def F_back_at(uu):
        return A_back * backscattering_shape(uu, u_c_back, w_back, u_on_back, du_on_back) if A_back > 0.0 else 0.0

    Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)
    inv_Kc = 1.0 / max(K_crit, 1e-15)
    exp_lo, exp_hi = -2.0 * sigma_clip, 2.0 * sigma_clip

    max_picard_err = 0.0
    max_picard_it = 0
    unconverged_count = 0

    def rhs_cell(rc, stc, ruc, rvc, phuc, phvc):
        rc_safe = rc if rc > r_floor else r_floor
        om2 = math.exp(max(exp_lo, min(exp_hi, 2.0 * stc)))
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * ruc * rvc / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        x = min(K_loc * inv_Kc, 1e10)
        x2 = x * x
        sw = x2 / (1.0 + x2)
        Ge = 1.0 - sw
        Le = Lambda_max * sw
        inv_r = 1.0 / rc_safe
        r_uv = -(ruc * rvc) * inv_r - 0.25 * om2 * inv_r + 0.25 * om2 * rc_safe * Le
        s_uv = (ruc * rvc + 0.25 * om2) * (inv_r * inv_r) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) * inv_r
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    def diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_s, dv_s):
        nonlocal max_picard_err, max_picard_it, unconverged_count
        r11 = r10 + r01 - r00
        st11 = st10 + st01 - st00
        p11 = p10 + p01 - p00
        area = du_s * dv_s
        inv_du = 1.0 / du_s
        inv_dv = 1.0 / dv_s
        base_r, base_s, base_p = r11, st11, p11
        r_d, r_v0 = r10 - r00, r01 - r00
        p_d, p_v0 = p10 - p00, p01 - p00
        r_sum3 = r00 + r10 + r01
        s_sum3 = st00 + st10 + st01
        converged = False
        err = 0.0
        for it in range(max_iter):
            r_avg = max(0.25 * (r_sum3 + r11), r_floor)
            st_avg = 0.25 * (s_sum3 + st11)
            ru_avg = 0.5 * (r_d + (r11 - r01)) * inv_du
            rv_avg = 0.5 * (r_v0 + (r11 - r10)) * inv_dv
            pu_avg = 0.5 * (p_d + (p11 - p01)) * inv_du
            pv_avg = 0.5 * (p_v0 + (p11 - p10)) * inv_dv
            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg)
            r11_new = base_r + area * r_uv
            st11_new = max(-sigma_clip, min(sigma_clip, base_s + area * s_uv))
            p11_new = base_p + area * p_uv
            om = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - om) * r11 + om * r11_new
            st11_u = (1.0 - om) * st11 + om * st11_new
            p11_u = (1.0 - om) * p11 + om * p11_new
            err = max(abs(r11_u - r11), abs(st11_u - st11), abs(p11_u - p11))
            r11, st11, p11 = r11_u, st11_u, p11_u
            if err < tol:
                converged = True
                max_picard_it = max(max_picard_it, it + 1)
                break
        if not converged:
            unconverged_count += 1
        max_picard_err = max(max_picard_err, err)
        return r11, st11, p11, converged

    r_rows, sig_rows, phi_rows = [r_init], [s0], [p0]
    u_phys, du_phys_list, c_gauge, F_back_rows = [0.0], [0.0], [0.0], [0.0]
    r_v0_cur, ru_v0_cur = r0, -0.5

    for i in range(1, max_rows):
        r_prev, s_prev, p_prev = r_rows[-1], sig_rows[-1], phi_rows[-1]
        valid_prev = np.where(np.isfinite(r_prev) & np.isfinite(s_prev))[0]
        c_target = float(np.max(s_prev[valid_prev]))
        c_prev = c_gauge[-1]
        du_t = du_tilde_0
        lim = c_rate_limit_phys * du_t
        c_i = max(0.0, c_prev + max(-lim, min(lim, c_target - c_prev)))
        du_i = du_t * math.exp(-2.0 * min(c_i, 300.0))
        u_prev = u_phys[-1]
        u_next = u_prev + du_i

        hu = du_i / 32
        r_b, ru_b = r_v0_cur, ru_v0_cur
        for sb in range(32):
            us = u_prev + sb * hu
            def rhs_b(uu, rr, ru):
                r_s = rr if rr > r_floor else r_floor
                fb = F_back_at(uu)
                return ru, -fb / r_s
            k1r, k1u = rhs_b(us, r_b, ru_b)
            k2r, k2u = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k1r, ru_b + 0.5 * hu * k1u)
            k3r, k3u = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k2r, ru_b + 0.5 * hu * k2u)
            k4r, k4u = rhs_b(us + hu, r_b + hu * k3r, ru_b + hu * k3u)
            r_b += (hu / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            ru_b += (hu / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        r_v0_cur, ru_v0_cur = r_b, ru_b
        st_prev = s_prev - c_i
        r_cur = np.full(N_v, np.nan)
        st_cur = np.full(N_v, np.nan)
        p_cur = np.full(N_v, np.nan)
        r_cur[0], st_cur[0], p_cur[0] = r_v0_cur, -c_i, 0.0
        for j in range(1, N_v):
            r11, st11, p11, _ = diamond_step(
                r_prev[j - 1], r_cur[j - 1], r_prev[j],
                st_prev[j - 1], st_cur[j - 1], st_prev[j],
                p_prev[j - 1], p_cur[j - 1], p_prev[j],
                du_t, dv,
            )
            r_cur[j], st_cur[j], p_cur[j] = r11, st11, p11
        r_rows.append(r_cur)
        sig_rows.append(st_cur + c_i)
        phi_rows.append(p_cur)
        u_phys.append(u_next)
        du_phys_list.append(du_i)
        c_gauge.append(c_i)
        F_back_rows.append(F_back_at(u_next))

    r_arr = np.array(r_rows)
    s_arr = np.array(sig_rows)
    p_arr = np.array(phi_rows)
    u_phys_arr = np.array(u_phys)
    du_exact = np.array(du_phys_list)
    c_arr = np.array(c_gauge)
    F_back_arr = np.array(F_back_rows)
    n_rows = r_arr.shape[0]

    du_from_up = np.diff(u_phys_arr)
    rel_du_err = np.abs(du_from_up - du_exact[1:]) / np.maximum(du_exact[1:], 1e-300)

    print(f"=== Diagnostic N_v={N_v}, rows={n_rows}, tol={tol} ===")
    print(f"  Picard: max_it={max_picard_it}, unconverged={unconverged_count}, max_err={max_picard_err:.3e}")
    print(f"  c_gauge: min={c_arr.min():.4f}, max={c_arr.max():.4f}, c_end={c_arr[-1]:.4f}")
    print(f"  u_phys : max={u_phys_arr[-1]:.6f}")
    print(f"  du_exact: min={du_exact[1:].min():.3e}, max={du_exact[1:].max():.3e}")
    print(f"  rel_err(u_phys[i]-u_phys[i-1] vs du_exact): max={rel_du_err.max():.3e}, median={np.median(rel_du_err):.3e}")
    # Check where c_arr hits rate limit or jumps
    dc = np.diff(c_arr) / du_tilde_0
    print(f"  |dc/du_tilde|: max={np.abs(dc).max():.4f}, count_at_limit={np.sum(np.abs(np.abs(dc) - c_rate_limit_phys) < 1e-6)}")

    # Compare naive nonuniform_du (using u_phys) vs exact du_exact vs compactified u_tilde!
    def nonunif_du_hmhp(arr, du_arr):
        """du_arr[i] = u[i] - u[i-1]"""
        n, m = arr.shape
        out = np.full((n, m), np.nan)
        for i in range(1, n - 1):
            hm, hp = du_arr[i], du_arr[i + 1]
            den = hm * hp * (hm + hp)
            out[i] = (hm * hm * arr[i + 1] + (hp * hp - hm * hm) * arr[i] - hp * hp * arr[i - 1]) / den
        return out

    def nonunif_duu_hmhp(arr, du_arr):
        n, m = arr.shape
        out = np.full((n, m), np.nan)
        for i in range(1, n - 1):
            hm, hp = du_arr[i], du_arr[i + 1]
            den = hm * hp * (hm + hp)
            out[i] = 2.0 * (hm * arr[i + 1] - (hm + hp) * arr[i] + hp * arr[i - 1]) / den
        return out

    r_u_old = _nonuniform_du(r_arr, u_phys_arr)
    r_uu_old = _nonuniform_duu(r_arr, u_phys_arr)
    r_u_ex = nonunif_du_hmhp(r_arr, du_exact)
    r_uu_ex = nonunif_duu_hmhp(r_arr, du_exact)

    # Core mask
    core = (r_arr[2:-2, 2:-2] < 2.0)
    print(f"  Core points (i=2..n-3, j=2..Nv-3): {int(np.sum(core))}")
    ru_rel = np.abs(r_u_old[2:-2, 2:-2] - r_u_ex[2:-2, 2:-2]) / np.maximum(np.abs(r_u_ex[2:-2, 2:-2]), 1e-30)
    ruu_rel = np.abs(r_uu_old[2:-2, 2:-2] - r_uu_ex[2:-2, 2:-2]) / np.maximum(np.abs(r_uu_ex[2:-2, 2:-2]), 1e-30)
    print(f"  Core rel diff (u_phys vs du_exact): r_u med={np.median(ru_rel[core]):.3e} max={np.max(ru_rel[core]):.3e}")
    print(f"  Core rel diff (u_phys vs du_exact): r_uu med={np.median(ruu_rel[core]):.3e} max={np.max(ruu_rel[core]):.3e}")


if __name__ == "__main__":
    run_diagnostic(N_v=200, du_tilde_0=0.16, max_rows=500, tol=1e-10)
