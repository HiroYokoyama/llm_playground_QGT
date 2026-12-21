#!/usr/bin/env python3
"""
Wave 19 Agent 6: Eliminating the Core B_u ~ 1e-4 Floor in the Covariant
Evaporating 4D Kruskal Markov-Mukhanov Double-Null PDE.

Adapted directly from Wave 18 Agent 6:
  /working_dir/c_37d7fd3d39dc4fd0/wave18_cov_bianchi_solver.py

Adds controlled ablation switches for:
  1. Picard tolerance tightening: tol in {1e-10, 1e-13, 1e-14} (with max_iter=30)
  2. Exact u-derivative evaluation (eliminating u_phys subtraction cancellation):
     - u_deriv_mode = "naive_up"          (W18 baseline: _nonuniform_du/duu on u_phys)
     - u_deriv_mode = "exact_du"          (factored exact slab steps hm=du_i, hp=du_{i+1})
     - u_deriv_mode = "compactified_utilde" (uniform u_tilde derivatives with exact Jacobian
                                             r_u = e^{2c} r_{u~},
                                             r_uu = e^{4c} (r_{u~u~} + 2 c_{u~} r_{u~}),
                                             so e^{-4c}(r_uu - 2 s_u r_u) = r_{u~u~} - 2 st_{u~} r_{u~})
  3. High-precision / compensated summation for integrated covariant constraints:
     - sum_mode = "standard"    (W18 float64 cumulative trapezoid)
     - sum_mode = "compensated" (Neumaier compensated summation + exact du_exact)
"""
import json
import math
import time
import numpy as np
from scipy.interpolate import CubicSpline


def hawking_flux_F(
    v, M_eff, alpha_H, M_ref=3.0, M_scale=0.5, v_on=8.0, dv_on=2.0, M_cut=0.05
):
    if alpha_H <= 0.0 or M_eff <= 0.0:
        return 0.0
    w_on = 0.5 * (1.0 + math.tanh((v - v_on) / dv_on))
    u = M_eff / max(M_scale, 1e-12)
    u2 = u * u
    u4 = u2 * u2
    ratio_ref = M_ref / max(M_scale, 1e-12)
    s_lim = u2 / (1.0 + u4)
    if M_cut > 0.0:
        z = M_eff / M_cut
        z2 = z * z
        s_pos = z2 / (1.0 + z2)
    else:
        s_pos = 1.0
    return float(alpha_H * (ratio_ref * ratio_ref) * s_lim * s_pos * w_on)


def backscattering_shape(u, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25):
    if u <= 0.0:
        return 0.0
    d = (u - u_c_back) / w_back
    w_on = 0.5 * (1.0 + math.tanh((u - u_on) / du_on))
    return float(math.exp(-d * d) * w_on)


def make_backscatter_amp(E_back_target, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25, u_max_int=7.0):
    if E_back_target <= 0.0:
        return 0.0
    ug = np.linspace(0.0, u_max_int, 2001)
    gv = np.array([backscattering_shape(float(x), u_c_back, w_back, u_on, du_on) for x in ug])
    integ = float(np.trapezoid(gv, ug)) if hasattr(np, "trapezoid") else float(np.trapz(gv, ug))
    return E_back_target / integ if integ > 0.0 else 0.0


def integrate_u0_initial_data(
    v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
    ode_sub=32, r_floor=1e-4,
):
    N_v = len(v_arr)
    dv = float(v_arr[1] - v_arr[0])
    inv_w2 = 1.0 / (w * w)

    def phi_v_at(vv):
        d = vv - v_c
        ph = amp * math.exp(-(d * d) * inv_w2)
        return ph * (-2.0 * d * inv_w2)

    r_init = np.full(N_v, np.nan)
    rv0 = np.full(N_v, np.nan)
    ru0 = np.full(N_v, np.nan)
    F_H_arr = np.zeros(N_v)
    M_eff_arr = np.zeros(N_v)
    m_raw_arr = np.full(N_v, np.nan)

    r_cur = float(r0)
    rv_cur = 0.5
    ru_cur = -0.5

    r_init[0] = r_cur
    rv0[0] = rv_cur
    ru0[0] = ru_cur
    m_raw_arr[0] = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
    M_eff_arr[0] = max(0.0, m_raw_arr[0])
    F_H_arr[0] = 0.0

    M_0 = 0.0
    undershoot_min = 0.0
    E_rad_int = 0.0
    E_rad_exact_int = 0.0
    E_scalar_exact_int = 0.0

    h = dv / ode_sub
    for j in range(1, N_v):
        v0 = float(v_arr[j - 1])
        for s in range(ode_sub):
            vs = v0 + s * h

            def rhs(vv, rr, rv, ru):
                r_s = rr if rr > r_floor else r_floor
                m_l = 0.5 * r_s * (1.0 + 4.0 * ru * rv)
                meff = m_l if m_l > 0.0 else 0.0
                pv = phi_v_at(vv)
                fh = hawking_flux_F(
                    vv, meff, alpha_H, M_ref=M_0_ref, M_scale=M_scale,
                    v_on=v_on, dv_on=dv_on, M_cut=M_cut,
                )
                dr = rv
                drv = -r_s * (pv * pv) + fh / r_s
                dru = -(ru * rv + 0.25) / r_s
                neg2ru = -2.0 * ru
                return dr, drv, dru, fh, neg2ru * fh, neg2ru * r_s * r_s * (pv * pv)

            k1r, k1v, k1u, f1, fe1, fs1 = rhs(vs, r_cur, rv_cur, ru_cur)
            k2r, k2v, k2u, f2, fe2, fs2 = rhs(vs + 0.5 * h, r_cur + 0.5 * h * k1r, rv_cur + 0.5 * h * k1v, ru_cur + 0.5 * h * k1u)
            k3r, k3v, k3u, f3, fe3, fs3 = rhs(vs + 0.5 * h, r_cur + 0.5 * h * k2r, rv_cur + 0.5 * h * k2v, ru_cur + 0.5 * h * k2u)
            k4r, k4v, k4u, f4, fe4, fs4 = rhs(vs + h, r_cur + h * k3r, rv_cur + h * k3v, ru_cur + h * k3u)

            r_cur += (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            rv_cur += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            ru_cur += (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            E_rad_int += (h / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
            E_rad_exact_int += (h / 6.0) * (fe1 + 2.0 * fe2 + 2.0 * fe3 + fe4)
            E_scalar_exact_int += (h / 6.0) * (fs1 + 2.0 * fs2 + 2.0 * fs3 + fs4)

            if r_cur < r_floor:
                break
            m_step = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
            if m_step < undershoot_min:
                undershoot_min = float(m_step)

        if r_cur < r_floor:
            r_init[j:] = np.nan
            break

        m_loc = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
        r_init[j] = r_cur
        rv0[j] = rv_cur
        ru0[j] = ru_cur
        m_raw_arr[j] = m_loc
        meff_j = max(0.0, float(m_loc))
        M_eff_arr[j] = meff_j
        F_H_arr[j] = hawking_flux_F(
            float(v_arr[j]), meff_j, alpha_H, M_ref=M_0_ref, M_scale=M_scale,
            v_on=v_on, dv_on=dv_on, M_cut=M_cut,
        )
        if m_loc > M_0:
            M_0 = float(m_loc)

    return {
        "r_init": r_init,
        "rv0": rv0,
        "ru0": ru0,
        "F_H_arr": F_H_arr,
        "M_eff_arr": M_eff_arr,
        "m_raw_arr": m_raw_arr,
        "M_0": M_0,
        "E_rad_int": E_rad_int,
        "E_rad_exact_int": E_rad_exact_int,
        "E_scalar_exact_int": E_scalar_exact_int,
        "undershoot_min": undershoot_min,
    }


def _nonuniform_du_up(arr, u_phys):
    """W18 naive 2nd-order non-uniform first derivative d/du using u_phys[i]-u_phys[i-1]."""
    n, m = arr.shape
    out = np.full((n, m), np.nan)
    for i in range(1, n - 1):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        den = hm * hp * (hm + hp)
        out[i] = (hm * hm * arr[i + 1] + (hp * hp - hm * hm) * arr[i] - hp * hp * arr[i - 1]) / den
    return out


def _nonuniform_duu_up(arr, u_phys):
    """W18 naive 2nd-order non-uniform second derivative d^2/du^2 using u_phys[i]-u_phys[i-1]."""
    n, m = arr.shape
    out = np.full((n, m), np.nan)
    for i in range(1, n - 1):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        den = hm * hp * (hm + hp)
        out[i] = 2.0 * (hm * arr[i + 1] - (hm + hp) * arr[i] + hp * arr[i - 1]) / den
    return out


def _factored_du(arr, du_t, c_arr):
    """
    Exact 2nd-order non-uniform d/du on slab steps du_i = du_t * exp(-2*c_i),
    factored by exp(2*c_i) / du_t so all intermediate ratios are O(1):
      d/du f_i = (exp(2*c_i)/du_t) * [a_+ f_{i+1} + a_0 f_i + a_- f_{i-1}]
    with hm_s = 1.0, hp_s = exp(2*(c_i - c_{i+1})).
    Returns (f_u_phys, f_u_scaled) where f_u_scaled = exp(-2*c_i) * f_u_phys.
    """
    n, m = arr.shape
    out_scaled = np.full((n, m), np.nan)
    out_phys = np.full((n, m), np.nan)
    inv_dut = 1.0 / du_t
    for i in range(1, n - 1):
        hm_s = 1.0
        hp_s = math.exp(max(-600.0, min(600.0, 2.0 * (c_arr[i] - c_arr[i + 1]))))
        den = hm_s * hp_s * (hm_s + hp_s)
        f_s = inv_dut * (
            hm_s * hm_s * arr[i + 1]
            + (hp_s * hp_s - hm_s * hm_s) * arr[i]
            - hp_s * hp_s * arr[i - 1]
        ) / den
        out_scaled[i] = f_s
        out_phys[i] = f_s * math.exp(2.0 * min(c_arr[i], 300.0))
    return out_phys, out_scaled


def _factored_duu(arr, du_t, c_arr):
    """
    Exact 2nd-order non-uniform d^2/du^2 on slab steps du_i = du_t * exp(-2*c_i),
    factored by exp(4*c_i) / du_t^2 so all intermediate ratios are O(1).
    Returns (f_uu_phys, f_uu_scaled) where f_uu_scaled = exp(-4*c_i) * f_uu_phys.
    """
    n, m = arr.shape
    out_scaled = np.full((n, m), np.nan)
    out_phys = np.full((n, m), np.nan)
    inv_dut2 = 1.0 / (du_t * du_t)
    for i in range(1, n - 1):
        hm_s = 1.0
        hp_s = math.exp(max(-600.0, min(600.0, 2.0 * (c_arr[i] - c_arr[i + 1]))))
        den = hm_s * hp_s * (hm_s + hp_s)
        f_s = 2.0 * inv_dut2 * (
            hm_s * arr[i + 1] - (hm_s + hp_s) * arr[i] + hp_s * arr[i - 1]
        ) / den
        out_scaled[i] = f_s
        out_phys[i] = f_s * math.exp(4.0 * min(c_arr[i], 150.0))
    return out_phys, out_scaled


def _med(lst):
    if not lst:
        return float("nan")
    arr = np.concatenate(lst)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else float("nan")


def _p95(lst):
    if not lst:
        return float("nan")
    arr = np.concatenate(lst)
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, 95)) if len(arr) else float("nan")


def solve_evap_mm_v19(
    N_v=200,
    du_tilde_0=0.16,
    max_rows=500,
    v_max=50.0,
    r0=8.0,
    amp=0.18,
    v_c=3.0,
    w=1.2,
    K_crit=10.0,
    beta_LC=2.0,
    alpha_H=3e-2,
    M_scale=0.5,
    M_cut=0.05,
    v_on=8.0,
    dv_on=2.0,
    eta_back=0.15,
    u_c_back=2.5,
    w_back=0.8,
    u_on_back=1.2,
    du_on_back=0.25,
    u_max_back_int=7.0,
    ode_sub=32,
    max_iter=30,
    tol=1e-10,
    c_rate_limit_phys=6.25,
    v_probe=48.0,
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
    scalar_mode="minimal",
    u_deriv_mode="exact_du",
    sum_mode="compensated",
):
    t0 = time.time()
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
    m_raw_u0 = u0_data["m_raw_arr"]
    M_0 = u0_data["M_0"]
    E_rad_exact = u0_data["E_rad_exact_int"]
    E_scalar_exact = u0_data["E_scalar_exact_int"]
    undershoot_min = u0_data["undershoot_min"]

    valid_u0 = np.where(np.isfinite(r_init))[0]
    M_init_final = float(m_raw_u0[valid_u0[-1]]) if len(valid_u0) > 0 else 0.0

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

    def rhs_cell(rc, stc, ruc, rvc, phuc, phvc, dGe_u=0.0, dGe_v=0.0):
        rc_safe = rc if rc > r_floor else r_floor
        two_s = 2.0 * stc
        if two_s > exp_hi:
            two_s = exp_hi
        elif two_s < exp_lo:
            two_s = exp_lo
        om2 = math.exp(two_s)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * ruc * rvc / om2)
        if abs(m_loc) > 1e100:
            return None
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
        if scalar_mode == "covariant" and Ge > 1e-12:
            p_uv -= 0.5 * (phvc * dGe_u + phuc * dGe_v) / Ge
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    max_picard_it = 0
    max_picard_err = 0.0
    unconverged_cells = 0

    def diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_s, dv_s):
        nonlocal max_picard_it, max_picard_err, unconverged_cells
        r11 = r10 + r01 - r00
        st11 = st10 + st01 - st00
        p11 = p10 + p01 - p00
        if r11 < r_floor or r11 > r_ceil:
            return None
        area = du_s * dv_s
        inv_du = 1.0 / du_s
        inv_dv = 1.0 / dv_s
        base_r = r10 + r01 - r00
        base_s = st10 + st01 - st00
        base_p = p10 + p01 - p00
        r_d = r10 - r00
        r_v0 = r01 - r00
        p_d = p10 - p00
        p_v0 = p01 - p00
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

            out = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg, 0.0, 0.0)
            if out is None:
                return None
            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = out
            r11_new = base_r + area * r_uv
            st11_new = base_s + area * s_uv
            p11_new = base_p + area * p_uv
            if not (math.isfinite(r11_new) and math.isfinite(st11_new) and math.isfinite(p11_new)):
                return None
            st11_new = max(-sigma_clip, min(sigma_clip, st11_new))
            om = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - om) * r11 + om * r11_new
            st11_u = (1.0 - om) * st11 + om * st11_new
            p11_u = (1.0 - om) * p11 + om * p11_new
            err = max(abs(r11_u - r11), abs(st11_u - st11), abs(p11_u - p11))
            r11, st11, p11 = r11_u, st11_u, p11_u
            if err < tol:
                converged = True
                if it + 1 > max_picard_it:
                    max_picard_it = it + 1
                break
        if not converged:
            unconverged_cells += 1
        if err > max_picard_err:
            max_picard_err = err
        if r11 < r_floor or r11 > r_ceil:
            return None
        r_avg = max(0.25 * (r_sum3 + r11), r_floor)
        st_avg = 0.25 * (s_sum3 + st11)
        ru_avg = 0.5 * (r_d + (r11 - r01)) * inv_du
        rv_avg = 0.5 * (r_v0 + (r11 - r10)) * inv_dv
        pu_avg = 0.5 * (p_d + (p11 - p01)) * inv_du
        pv_avg = 0.5 * (p_v0 + (p11 - p10)) * inv_dv
        out = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg, 0.0, 0.0)
        if out is None:
            return None
        _, _, _, m_loc, K_loc, Ge, Le = out
        return r11, st11, p11, m_loc, K_loc, Ge, Le, converged

    r_rows = [r_init]
    sig_rows = [s0]
    phi_rows = [p0]
    u_phys = [0.0]
    du_exact_list = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0]
    F_back_rows = [0.0]

    r_v0_cur = r0
    ru_v0_cur = -0.5
    E_back_int = 0.0
    crashed = False
    r_min = float("inf")
    K_max = 0.0
    m_max = 0.0
    substep_triggers = 0
    sigma_cap_hits = 0
    n_bsub = 32

    for i in range(1, max_rows):
        r_prev = r_rows[-1]
        s_prev = sig_rows[-1]
        p_prev = phi_rows[-1]
        valid_prev = np.where(np.isfinite(r_prev) & np.isfinite(s_prev))[0]
        if len(valid_prev) < 2:
            break

        c_target = float(np.max(s_prev[valid_prev]))
        c_prev = c_gauge[-1]
        du_t = du_tilde_0
        lim = c_rate_limit_phys * du_t
        c_i = max(0.0, c_prev + max(-lim, min(lim, c_target - c_prev)))

        du_i = du_t * math.exp(-2.0 * min(c_i, 300.0))
        u_prev = u_phys[-1]
        u_next = u_prev + du_i
        ut_next = u_tilde[-1] + du_t

        hu = du_i / n_bsub
        r_b = r_v0_cur
        ru_b = ru_v0_cur
        for sb in range(n_bsub):
            us = u_prev + sb * hu

            def rhs_b(uu, rr, ru):
                r_s = rr if rr > r_floor else r_floor
                fb = F_back_at(uu)
                return ru, -fb / r_s, fb

            k1r, k1u, f1 = rhs_b(us, r_b, ru_b)
            k2r, k2u, f2 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k1r, ru_b + 0.5 * hu * k1u)
            k3r, k3u, f3 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k2r, ru_b + 0.5 * hu * k2u)
            k4r, k4u, f4 = rhs_b(us + hu, r_b + hu * k3r, ru_b + hu * k3u)
            r_b += (hu / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            ru_b += (hu / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            E_back_int += (hu / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)

        if r_b < r_floor:
            break
        r_v0_cur = r_b
        ru_v0_cur = ru_b
        fb_next = F_back_at(u_next)

        st_prev = s_prev - c_i
        r_cur = np.full(N_v, np.nan)
        st_cur = np.full(N_v, np.nan)
        p_cur = np.full(N_v, np.nan)
        r_cur[0] = r_v0_cur
        st_cur[0] = -c_i
        p_cur[0] = 0.0

        row_hit_ceil = False
        for j in range(1, N_v):
            r00, r10, r01 = r_prev[j - 1], r_cur[j - 1], r_prev[j]
            if np.isnan(r00) or np.isnan(r10) or np.isnan(r01):
                break
            st00, st10, st01 = st_prev[j - 1], st_cur[j - 1], st_prev[j]
            p00, p10, p01 = p_prev[j - 1], p_cur[j - 1], p_prev[j]

            res = diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_t, dv)
            if (res is None or not res[7]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_s, dv_s = du_t / ns, dv / ns
                sr = np.zeros((ns + 1, ns + 1))
                ss = np.zeros((ns + 1, ns + 1))
                sp = np.zeros((ns + 1, ns + 1))
                for a in range(ns + 1):
                    fa = a / ns
                    sr[a, 0] = (1.0 - fa) * r00 + fa * r10
                    ss[a, 0] = (1.0 - fa) * st00 + fa * st10
                    sp[a, 0] = (1.0 - fa) * p00 + fa * p10
                    sr[0, a] = (1.0 - fa) * r00 + fa * r01
                    ss[0, a] = (1.0 - fa) * st00 + fa * st01
                    sp[0, a] = (1.0 - fa) * p00 + fa * p01
                ok = True
                m_loc = K_loc = Ge = 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step(
                            sr[a - 1, b - 1], sr[a, b - 1], sr[a - 1, b],
                            ss[a - 1, b - 1], ss[a, b - 1], ss[a - 1, b],
                            sp[a - 1, b - 1], sp[a, b - 1], sp[a - 1, b],
                            du_s, dv_s,
                        )
                        if sub_res is None:
                            ok = False
                            break
                        sr[a, b], ss[a, b], sp[a, b] = sub_res[0], sub_res[1], sub_res[2]
                        m_loc, K_loc, Ge = sub_res[3], sub_res[4], sub_res[5]
                    if not ok:
                        break
                if not ok:
                    if r10 > 0.5 * r_ceil or r01 > 0.5 * r_ceil:
                        row_hit_ceil = True
                        break
                    crashed = True
                    break
                r11, st11, p11 = sr[ns, ns], ss[ns, ns], sp[ns, ns]
            elif res is None:
                if r10 > 0.5 * r_ceil or r01 > 0.5 * r_ceil:
                    row_hit_ceil = True
                    break
                crashed = True
                break
            else:
                r11, st11, p11, m_loc, K_loc, Ge, Le, _ = res

            if abs(st11) >= sigma_clip - 1e-6:
                sigma_cap_hits += 1
            r_cur[j] = r11
            st_cur[j] = st11
            p_cur[j] = p11
            if r11 < r_min:
                r_min = float(r11)
            if K_loc > K_max:
                K_max = float(K_loc)
            if m_loc > m_max:
                m_max = float(m_loc)

        if crashed:
            break

        r_rows.append(r_cur)
        sig_rows.append(st_cur + c_i)
        phi_rows.append(p_cur)
        u_phys.append(u_next)
        du_exact_list.append(du_i)
        u_tilde.append(ut_next)
        c_gauge.append(c_i)
        F_back_rows.append(fb_next)

        if row_hit_ceil and np.sum(np.isfinite(r_cur)) < 10:
            break

    r_arr = np.array(r_rows)
    s_arr = np.array(sig_rows)
    p_arr = np.array(phi_rows)
    u_phys_arr = np.array(u_phys)
    du_exact_arr = np.array(du_exact_list)
    c_arr = np.array(c_gauge)
    F_back_arr = np.array(F_back_rows)
    n_rows = r_arr.shape[0]

    # --- Apparent horizon locus A_AH(v_probe) ---
    rv_grid = np.full((n_rows, N_v), np.nan)
    rv_grid[:, 1:-1] = (r_arr[:, 2:] - r_arr[:, :-2]) / (2.0 * dv)
    ah_v, ah_A = [], []
    for j in range(1, N_v - 1):
        col = rv_grid[:, j]
        rcol = r_arr[:, j]
        for i in range(1, n_rows):
            if np.isnan(col[i - 1]) or np.isnan(col[i]):
                continue
            if col[i - 1] > 0.0 and col[i] <= 0.0:
                frac = col[i - 1] / (col[i - 1] - col[i]) if col[i - 1] != col[i] else 0.0
                r_ah = float((1.0 - frac) * rcol[i - 1] + frac * rcol[i])
                ah_v.append(float(v_arr[j]))
                ah_A.append(float(4.0 * math.pi * r_ah * r_ah))
                break
    ah_v_arr = np.array(ah_v)
    ah_A_arr = np.array(ah_A)
    A_ah_vprobe = float(CubicSpline(ah_v_arr, ah_A_arr)(v_probe)) if (
        len(ah_v_arr) >= 4 and ah_v_arr[0] <= v_probe <= ah_v_arr[-1]
    ) else float("nan")

    # --- Fixed physical probe v_probe = 48.0 ---
    r_slice = np.full(n_rows, np.nan)
    s_slice = np.full(n_rows, np.nan)
    rv_slice = np.full(n_rows, np.nan)
    for i in range(n_rows):
        ok = np.isfinite(r_arr[i])
        if np.sum(ok) < 4:
            continue
        vx = v_arr[ok]
        if v_probe < vx[0] or v_probe > vx[-1]:
            continue
        cs_r = CubicSpline(vx, r_arr[i, ok])
        cs_s = CubicSpline(vx, s_arr[i, ok])
        r_slice[i] = float(cs_r(v_probe))
        s_slice[i] = float(cs_s(v_probe))
        rv_slice[i] = float(cs_r(v_probe, 1))

    core_r_vals, core_m_vals, core_K_vals = [], [], []
    for i in range(1, n_rows - 1):
        if not (np.isfinite(r_slice[i - 1]) and np.isfinite(r_slice[i]) and np.isfinite(r_slice[i + 1])):
            continue
        if not (np.isfinite(rv_slice[i]) and np.isfinite(s_slice[i])):
            continue
        hm = du_exact_arr[i]
        hp = du_exact_arr[i + 1]
        if hm <= 1e-300 or hp <= 1e-300:
            continue
        r_u_sl = (hm * hm * r_slice[i + 1] + (hp * hp - hm * hm) * r_slice[i] - hp * hp * r_slice[i - 1]) / (hm * hp * (hm + hp))
        om2 = math.exp(max(exp_lo, min(exp_hi, 2.0 * s_slice[i])))
        rc_safe = max(r_slice[i], r_floor)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * r_u_sl * rv_slice[i] / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        if rc_safe < 2.0:
            core_r_vals.append(float(rc_safe))
            core_m_vals.append(float(m_loc))
            core_K_vals.append(float(K_loc))

    r_core_end = float(core_r_vals[-1]) if core_r_vals else float("nan")
    m_core_end = float(core_m_vals[-1]) if core_m_vals else float("nan")
    K_core_end = float(core_K_vals[-1]) if core_K_vals else float("nan")

    # =====================================================================
    # BARE RAYCHAUDHURI + EXACT COVARIANT DIFFERENTIAL & INTEGRATED BIANCHI
    # =====================================================================
    r_v = np.full((n_rows, N_v), np.nan)
    r_vv = np.full((n_rows, N_v), np.nan)
    s_v = np.full((n_rows, N_v), np.nan)
    p_v = np.full((n_rows, N_v), np.nan)
    r_v[:, 1:-1] = (r_arr[:, 2:] - r_arr[:, :-2]) / (2.0 * dv)
    r_vv[:, 1:-1] = (r_arr[:, 2:] - 2.0 * r_arr[:, 1:-1] + r_arr[:, :-2]) / (dv * dv)
    s_v[:, 1:-1] = (s_arr[:, 2:] - s_arr[:, :-2]) / (2.0 * dv)
    p_v[:, 1:-1] = (p_arr[:, 2:] - p_arr[:, :-2]) / (2.0 * dv)

    scale_u_arr = np.exp(-2.0 * np.minimum(c_arr, 300.0))
    su2_arr = scale_u_arr * scale_u_arr

    if u_deriv_mode == "naive_up":
        r_u = _nonuniform_du_up(r_arr, u_phys_arr)
        r_uu = _nonuniform_duu_up(r_arr, u_phys_arr)
        s_u = _nonuniform_du_up(s_arr, u_phys_arr)
        p_u = _nonuniform_du_up(p_arr, u_phys_arr)
        r_u_sc = r_u * scale_u_arr[:, None]
        r_uu_sc = r_uu * su2_arr[:, None]
        s_u_sc = s_u * scale_u_arr[:, None]
        p_u_sc = p_u * scale_u_arr[:, None]
    elif u_deriv_mode == "exact_du":
        r_u, r_u_sc = _factored_du(r_arr, du_tilde_0, c_arr)
        r_uu, r_uu_sc = _factored_duu(r_arr, du_tilde_0, c_arr)
        s_u, s_u_sc = _factored_du(s_arr, du_tilde_0, c_arr)
        p_u, p_u_sc = _factored_du(p_arr, du_tilde_0, c_arr)
    elif u_deriv_mode == "compactified_utilde":
        # Uniform u_tilde derivatives with exact Jacobian transformation:
        #   du/du~ = e^{-2c}  =>  d/du = e^{2c} d/du~,
        #   r_uu = e^{4c} (r_{u~u~} + 2 c_{u~} r_{u~}),
        #   s_u  = e^{2c} (st_{u~} + c_{u~}).
        # Scaled by e^{-2c} / e^{-4c} to stay O(1) everywhere!
        inv_2dut = 1.0 / (2.0 * du_tilde_0)
        inv_dut2 = 1.0 / (du_tilde_0 * du_tilde_0)
        r_u_sc = np.full((n_rows, N_v), np.nan)
        r_uu_sc = np.full((n_rows, N_v), np.nan)
        s_u_sc = np.full((n_rows, N_v), np.nan)
        p_u_sc = np.full((n_rows, N_v), np.nan)
        c_ut = np.full(n_rows, np.nan)
        c_ut[1:-1] = (c_arr[2:] - c_arr[:-2]) * inv_2dut
        r_u_sc[1:-1] = (r_arr[2:] - r_arr[:-2]) * inv_2dut
        r_utut = (r_arr[2:] - 2.0 * r_arr[1:-1] + r_arr[:-2]) * inv_dut2
        r_uu_sc[1:-1] = r_utut + 2.0 * c_ut[1:-1, None] * r_u_sc[1:-1]
        s_u_sc[1:-1] = (s_arr[2:] - s_arr[:-2]) * inv_2dut
        p_u_sc[1:-1] = (p_arr[2:] - p_arr[:-2]) * inv_2dut
        r_u = r_u_sc / scale_u_arr[:, None]
        r_uu = r_uu_sc / su2_arr[:, None]
        s_u = s_u_sc / scale_u_arr[:, None]
        p_u = p_u_sc / scale_u_arr[:, None]
    else:
        raise ValueError(f"Unknown u_deriv_mode: {u_deriv_mode}")

    om2_g = np.exp(np.clip(2.0 * s_arr, exp_lo, exp_hi))
    # Scaled om2_tilde = exp(2*(s - c)) = om2 * exp(-2*c)
    om2_sc = np.exp(np.clip(2.0 * (s_arr - c_arr[:, None]), exp_lo, exp_hi))
    r_safe_g = np.maximum(r_arr, r_floor)
    m_g = 0.5 * r_safe_g * (1.0 + 4.0 * r_u_sc * r_v / om2_sc)
    K_g = 48.0 * (m_g * m_g) / (r_safe_g ** 6)
    x_g = np.minimum(np.maximum(0.0, K_g) * inv_Kc, 1e10)
    x2_g = x_g * x_g
    sw_g = x2_g / (1.0 + x2_g)
    Ge_g = 1.0 - sw_g
    Le_g = Lambda_max * sw_g

    # Bare Raychaudhuri constraint fields (compute Cu_sc = e^{-4c} Cu_bare directly in O(1)!)
    Cv_bare = r_vv - 2.0 * s_v * r_v + r_safe_g * Ge_g * p_v * p_v - F_H_arr[None, :] / r_safe_g
    Cu_sc = (
        r_uu_sc
        - 2.0 * s_u_sc * r_u_sc
        + r_safe_g * Ge_g * (p_u_sc * p_u_sc)
        + (F_back_arr * su2_arr)[:, None] / r_safe_g
    )
    Cu_bare = Cu_sc / su2_arr[:, None]
    rCv = r_safe_g * Cv_bare
    rCu_sc = r_safe_g * Cu_sc
    rCu = r_safe_g * Cu_bare

    # Gradients of G_eff(K) and Lambda_eff(K)
    dGe_v = np.full((n_rows, N_v), np.nan)
    dLe_v = np.full((n_rows, N_v), np.nan)
    dGe_v[:, 1:-1] = (Ge_g[:, 2:] - Ge_g[:, :-2]) / (2.0 * dv)
    dLe_v[:, 1:-1] = (Le_g[:, 2:] - Le_g[:, :-2]) / (2.0 * dv)
    if u_deriv_mode == "naive_up":
        dGe_u = _nonuniform_du_up(Ge_g, u_phys_arr)
        dLe_u = _nonuniform_du_up(Le_g, u_phys_arr)
        dGe_u_sc = dGe_u * scale_u_arr[:, None]
        dLe_u_sc = dLe_u * scale_u_arr[:, None]
        d_u_rCv_sc = _nonuniform_du_up(rCv, u_phys_arr) * scale_u_arr[:, None]
    elif u_deriv_mode == "exact_du":
        _, dGe_u_sc = _factored_du(Ge_g, du_tilde_0, c_arr)
        _, dLe_u_sc = _factored_du(Le_g, du_tilde_0, c_arr)
        _, d_u_rCv_sc = _factored_du(rCv, du_tilde_0, c_arr)
    else:
        inv_2dut = 1.0 / (2.0 * du_tilde_0)
        dGe_u_sc = np.full((n_rows, N_v), np.nan)
        dLe_u_sc = np.full((n_rows, N_v), np.nan)
        d_u_rCv_sc = np.full((n_rows, N_v), np.nan)
        dGe_u_sc[1:-1] = (Ge_g[2:] - Ge_g[:-2]) * inv_2dut
        dLe_u_sc[1:-1] = (Le_g[2:] - Le_g[:-2]) * inv_2dut
        d_u_rCv_sc[1:-1] = (rCv[2:] - rCv[:-2]) * inv_2dut

    # Scaled Bianchi flux RHS:
    #   flux_v_sc = e^{-2c} * flux_v  (matches d_{u~}(r C_v^bare))
    #   flux_u_sc = e^{-4c} * flux_u  (matches d_v(r e^{-4c} C_u^bare))
    flux_v_G_sc = (r_safe_g ** 2) * (p_v ** 2) * dGe_u_sc
    flux_v_L_sc = 0.25 * om2_sc * (r_safe_g ** 2) * dLe_v
    flux_v_sc = flux_v_G_sc + flux_v_L_sc

    flux_u_G_sc = (r_safe_g ** 2) * (p_u_sc ** 2) * dGe_v
    flux_u_L_sc = 0.25 * om2_sc * (r_safe_g ** 2) * dLe_u_sc
    flux_u_sc = flux_u_G_sc + flux_u_L_sc

    d_v_rCu_sc = np.full((n_rows, N_v), np.nan)
    d_v_rCu_sc[:, 1:-1] = (rCu_sc[:, 2:] - rCu_sc[:, :-2]) / (2.0 * dv)

    # Integrated covariant Raychaudhuri constraints
    if sum_mode == "standard":
        Sv_int = np.full((n_rows, N_v), np.nan)
        Sv_int[1, :] = np.where(np.isfinite(rCv[1, :]), rCv[1, :], np.nan)
        flux_v_phys = flux_v_sc / scale_u_arr[:, None]
        for i in range(2, n_rows - 1):
            du_s = u_phys_arr[i] - u_phys_arr[i - 1]
            ok = np.isfinite(Sv_int[i - 1]) & np.isfinite(flux_v_phys[i - 1]) & np.isfinite(flux_v_phys[i])
            Sv_int[i, ok] = Sv_int[i - 1, ok] + 0.5 * du_s * (flux_v_phys[i - 1, ok] + flux_v_phys[i, ok])
            new_ok = (~np.isfinite(Sv_int[i - 1])) & np.isfinite(rCv[i])
            Sv_int[i, new_ok] = rCv[i, new_ok]

        Su_int_sc = np.full((n_rows, N_v), np.nan)
        Su_int_sc[:, 1] = np.where(np.isfinite(rCu_sc[:, 1]), rCu_sc[:, 1], np.nan)
        for j in range(2, N_v - 1):
            ok = np.isfinite(Su_int_sc[:, j - 1]) & np.isfinite(flux_u_sc[:, j - 1]) & np.isfinite(flux_u_sc[:, j])
            Su_int_sc[ok, j] = Su_int_sc[ok, j - 1] + 0.5 * dv * (flux_u_sc[ok, j - 1] + flux_u_sc[ok, j])
            new_ok = (~np.isfinite(Su_int_sc[:, j - 1])) & np.isfinite(rCu_sc[:, j])
            Su_int_sc[new_ok, j] = rCu_sc[new_ok, j]
    else:
        # Neumaier compensated summation directly in O(1) scaled coordinates
        Sv_int = np.full((n_rows, N_v), np.nan)
        Sv_c = np.zeros(N_v)
        Sv_int[1, :] = np.where(np.isfinite(rCv[1, :]), rCv[1, :], np.nan)
        for i in range(2, n_rows - 1):
            ok = np.isfinite(Sv_int[i - 1]) & np.isfinite(flux_v_sc[i - 1]) & np.isfinite(flux_v_sc[i])
            if np.any(ok):
                inc = 0.5 * du_tilde_0 * (flux_v_sc[i - 1, ok] + flux_v_sc[i, ok])
                s_old = Sv_int[i - 1, ok]
                t = s_old + inc
                Sv_c[ok] += np.where(np.abs(s_old) >= np.abs(inc), (s_old - t) + inc, (inc - t) + s_old)
                Sv_int[i, ok] = t
            new_ok = (~np.isfinite(Sv_int[i - 1])) & np.isfinite(rCv[i])
            if np.any(new_ok):
                Sv_int[i, new_ok] = rCv[i, new_ok]
                Sv_c[new_ok] = 0.0
            if np.any(ok):
                # Store compensated view separately for residual eval
                pass
        # Re-do cleanly with compensated array
        Sv_int = np.full((n_rows, N_v), np.nan)
        Sv_sum = np.zeros(N_v)
        Sv_comp = np.zeros(N_v)
        init_v = np.isfinite(rCv[1, :])
        Sv_sum[init_v] = rCv[1, init_v]
        Sv_int[1, init_v] = rCv[1, init_v]
        for i in range(2, n_rows - 1):
            ok = np.isfinite(Sv_int[i - 1]) & np.isfinite(flux_v_sc[i - 1]) & np.isfinite(flux_v_sc[i])
            if np.any(ok):
                inc = 0.5 * du_tilde_0 * (flux_v_sc[i - 1, ok] + flux_v_sc[i, ok])
                s_old = Sv_sum[ok]
                t = s_old + inc
                Sv_comp[ok] += np.where(np.abs(s_old) >= np.abs(inc), (s_old - t) + inc, (inc - t) + s_old)
                Sv_sum[ok] = t
                Sv_int[i, ok] = t + Sv_comp[ok]
            new_ok = (~np.isfinite(Sv_int[i - 1])) & np.isfinite(rCv[i])
            if np.any(new_ok):
                Sv_sum[new_ok] = rCv[i, new_ok]
                Sv_comp[new_ok] = 0.0
                Sv_int[i, new_ok] = rCv[i, new_ok]

        Su_int_sc = np.full((n_rows, N_v), np.nan)
        Su_sum = np.zeros(n_rows)
        Su_comp = np.zeros(n_rows)
        init_u = np.isfinite(rCu_sc[:, 1])
        Su_sum[init_u] = rCu_sc[init_u, 1]
        Su_int_sc[init_u, 1] = rCu_sc[init_u, 1]
        for j in range(2, N_v - 1):
            ok = np.isfinite(Su_int_sc[:, j - 1]) & np.isfinite(flux_u_sc[:, j - 1]) & np.isfinite(flux_u_sc[:, j])
            if np.any(ok):
                inc = 0.5 * dv * (flux_u_sc[ok, j - 1] + flux_u_sc[ok, j])
                s_old = Su_sum[ok]
                t = s_old + inc
                Su_comp[ok] += np.where(np.abs(s_old) >= np.abs(inc), (s_old - t) + inc, (inc - t) + s_old)
                Su_sum[ok] = t
                Su_int_sc[ok, j] = t + Su_comp[ok]
            new_ok = (~np.isfinite(Su_int_sc[:, j - 1])) & np.isfinite(rCu_sc[:, j])
            if np.any(new_ok):
                Su_sum[new_ok] = rCu_sc[new_ok, j]
                Su_comp[new_ok] = 0.0
                Su_int_sc[new_ok, j] = rCu_sc[new_ok, j]

    # Collect region-decomposed residuals
    bu_bare_core, bv_bare_core = [], []
    bv_u0 = []
    bu_diff_cov_all, bv_diff_cov_all = [], []
    bu_diff_cov_core, bv_diff_cov_core = [], []
    bu_int_cov_all, bv_int_cov_all = [], []
    bu_int_cov_ext, bv_int_cov_ext = [], []
    bu_int_cov_core, bv_int_cov_core = [], []
    bu_int_cov_core_p95 = []

    for i in range(1, n_rows - 1):
        rc_i = r_safe_g[i, 1:-1]
        Cu_i = Cu_sc[i, 1:-1]
        su_i = (np.abs(r_uu_sc[i, 1:-1]) + np.abs(2.0 * s_u_sc[i, 1:-1] * r_u_sc[i, 1:-1])
                + np.abs(rc_i * Ge_g[i, 1:-1] * p_u_sc[i, 1:-1] ** 2)
                + np.abs(F_back_arr[i] * su2_arr[i] / rc_i)) + 1e-6
        Cv_i = Cv_bare[i, 1:-1]
        sv_i = (np.abs(r_vv[i, 1:-1]) + np.abs(2.0 * s_v[i, 1:-1] * r_v[i, 1:-1])
                + np.abs(rc_i * Ge_g[i, 1:-1] * p_v[i, 1:-1] ** 2)
                + np.abs(F_H_arr[1:-1] / rc_i)) + 1e-6
        ok = np.isfinite(Cu_i) & np.isfinite(Cv_i) & np.isfinite(su_i) & np.isfinite(sv_i)
        if not np.any(ok):
            continue
        nu = np.abs(Cu_i[ok]) / su_i[ok]
        nv = np.abs(Cv_i[ok]) / sv_i[ok]
        if i == 1:
            bv_u0.append(nv)
        mc = rc_i[ok] < 2.0
        if np.any(mc):
            bu_bare_core.append(nu[mc])
            bv_bare_core.append(nv[mc])

    for i in range(2, n_rows - 2):
        rc_i = r_safe_g[i, 2:-2]
        K_i = K_g[i, 2:-2]

        # Diff covariant Bianchi (scaled identically in numerator & denominator)
        lhs_v = d_u_rCv_sc[i, 2:-2]
        g_v = flux_v_G_sc[i, 2:-2]
        l_v = flux_v_L_sc[i, 2:-2]
        lhs_u = d_v_rCu_sc[i, 2:-2]
        g_u = flux_u_G_sc[i, 2:-2]
        l_u = flux_u_L_sc[i, 2:-2]

        ok_d = (
            np.isfinite(lhs_v) & np.isfinite(g_v) & np.isfinite(l_v)
            & np.isfinite(lhs_u) & np.isfinite(g_u) & np.isfinite(l_u)
        )
        if np.any(ok_d):
            den_v = np.abs(lhs_v[ok_d]) + np.abs(g_v[ok_d]) + np.abs(l_v[ok_d]) + 1e-6
            bv_c = np.abs(lhs_v[ok_d] - (g_v[ok_d] + l_v[ok_d])) / den_v
            den_u = np.abs(lhs_u[ok_d]) + np.abs(g_u[ok_d]) + np.abs(l_u[ok_d]) + 1e-6
            bu_c = np.abs(lhs_u[ok_d] - (g_u[ok_d] + l_u[ok_d])) / den_u
            bv_diff_cov_all.append(bv_c)
            bu_diff_cov_all.append(bu_c)
            mc = rc_i[ok_d] < 2.0
            if np.any(mc):
                bv_diff_cov_core.append(bv_c[mc])
                bu_diff_cov_core.append(bu_c[mc])

        # Integrated covariant Raychaudhuri
        sv_i = (np.abs(r_vv[i, 2:-2]) + np.abs(2.0 * s_v[i, 2:-2] * r_v[i, 2:-2])
                + np.abs(rc_i * Ge_g[i, 2:-2] * p_v[i, 2:-2] ** 2)
                + np.abs(F_H_arr[2:-2] / rc_i)
                + np.abs(Sv_int[i, 2:-2] / rc_i)) + 1e-6
        Cv_c = (rCv[i, 2:-2] - Sv_int[i, 2:-2]) / rc_i

        su_i = (np.abs(r_uu_sc[i, 2:-2]) + np.abs(2.0 * s_u_sc[i, 2:-2] * r_u_sc[i, 2:-2])
                + np.abs(rc_i * Ge_g[i, 2:-2] * p_u_sc[i, 2:-2] ** 2)
                + np.abs(F_back_arr[i] * su2_arr[i] / rc_i)
                + np.abs(Su_int_sc[i, 2:-2] / rc_i)) + 1e-6
        Cu_c = (rCu_sc[i, 2:-2] - Su_int_sc[i, 2:-2]) / rc_i

        ok_v = np.isfinite(Cv_c) & np.isfinite(sv_i)
        ok_u = np.isfinite(Cu_c) & np.isfinite(su_i)
        if np.any(ok_v):
            nv = np.abs(Cv_c[ok_v]) / sv_i[ok_v]
            bv_int_cov_all.append(nv)
            me = (rc_i[ok_v] > 3.0) & (K_i[ok_v] < 1e-2)
            if np.any(me):
                bv_int_cov_ext.append(nv[me])
            mc = rc_i[ok_v] < 2.0
            if np.any(mc):
                bv_int_cov_core.append(nv[mc])
        if np.any(ok_u):
            nu = np.abs(Cu_c[ok_u]) / su_i[ok_u]
            bu_int_cov_all.append(nu)
            me = (rc_i[ok_u] > 3.0) & (K_i[ok_u] < 1e-2)
            if np.any(me):
                bu_int_cov_ext.append(nu[me])
            mc = rc_i[ok_u] < 2.0
            if np.any(mc):
                bu_int_cov_core.append(nu[mc])

    return {
        "N_v": int(N_v),
        "rows_taken": int(n_rows),
        "tol": float(tol),
        "u_deriv_mode": u_deriv_mode,
        "sum_mode": sum_mode,
        "scalar_mode": scalar_mode,
        "max_picard_it": int(max_picard_it),
        "unconverged_cells": int(unconverged_cells),
        "max_picard_err": float(max_picard_err),
        "r_min": float(r_min),
        "r_core_end": r_core_end,
        "m_core_end": m_core_end,
        "K_core_end": K_core_end,
        "A_ah_vprobe": A_ah_vprobe,
        "B_u_bare_core": _med(bu_bare_core),
        "B_v_bare_core": _med(bv_bare_core),
        "B_v_u0_med": _med(bv_u0),
        "B_u_diff_cov_all": _med(bu_diff_cov_all),
        "B_v_diff_cov_all": _med(bv_diff_cov_all),
        "B_u_diff_cov_core": _med(bu_diff_cov_core),
        "B_v_diff_cov_core": _med(bv_diff_cov_core),
        "B_u_diff_cov_core_p95": _p95(bu_diff_cov_core),
        "B_v_diff_cov_core_p95": _p95(bv_diff_cov_core),
        "B_u_int_cov_all": _med(bu_int_cov_all),
        "B_v_int_cov_all": _med(bv_int_cov_all),
        "B_u_int_cov_ext": _med(bu_int_cov_ext),
        "B_v_int_cov_ext": _med(bv_int_cov_ext),
        "B_u_int_cov_core": _med(bu_int_cov_core),
        "B_v_int_cov_core": _med(bv_int_cov_core),
        "B_u_int_cov_core_p95": _p95(bu_int_cov_core),
        "B_v_int_cov_core_p95": _p95(bv_int_cov_core),
        "crashed": bool(crashed),
        "elapsed_s": float(time.time() - t0),
    }


if __name__ == "__main__":
    print("Quick smoke test N_v=200 (exact_du, tol=1e-13)...")
    r = solve_evap_mm_v19(N_v=200, du_tilde_0=0.16, max_rows=500, tol=1e-13, u_deriv_mode="exact_du", sum_mode="compensated")
    for k in ["B_u_diff_cov_all", "B_v_diff_cov_all", "B_u_diff_cov_core", "B_v_diff_cov_core",
              "B_u_int_cov_all", "B_v_int_cov_all", "B_u_int_cov_core", "B_v_int_cov_core",
              "r_min", "r_core_end", "m_core_end", "K_core_end", "A_ah_vprobe",
              "max_picard_it", "unconverged_cells", "elapsed_s"]:
        print(f"  {k:24s}: {r[k]}")
