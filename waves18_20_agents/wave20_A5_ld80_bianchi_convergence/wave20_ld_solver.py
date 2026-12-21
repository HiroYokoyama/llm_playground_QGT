#!/usr/bin/env python3
"""
Wave 20 Agent 5: 80-bit Extended-Precision (np.longdouble, ~19.2 decimal digits,
eps = 1.084e-19) 4D Kruskal Markov-Mukhanov Double-Null PDE Solver.

Provides a fast native-hardware extended-precision cross-check alongside
the full 106-bit Double-Double (~31.5 decimal digits) solver `wave20_dd_solver.py`.
Uses exact slab-factored u-derivatives (exact_du) and compensated/longdouble
Bianchi diagnostics on N_v in {100, 200, 400, 800}.
"""
import json
import math
import time
import numpy as np
from scipy.interpolate import CubicSpline

LD = np.longdouble
ONE = LD(1.0)
ZERO = LD(0.0)
HALF = LD(0.5)
TWO = LD(2.0)
FOUR = LD(4.0)
SIX = LD(6.0)
QUARTER = LD(0.25)


def hawking_flux_F_ld(
    v, M_eff, alpha_H, M_ref=LD(3.0), M_scale=LD(0.5), v_on=LD(8.0), dv_on=LD(2.0), M_cut=LD(0.05)
):
    if alpha_H <= ZERO or M_eff <= ZERO:
        return ZERO
    w_on = HALF * (ONE + np.tanh((v - v_on) / dv_on))
    ms = M_scale if M_scale > LD(1e-12) else LD(1e-12)
    u = M_eff / ms
    u2 = u * u
    u4 = u2 * u2
    ratio_ref = M_ref / ms
    s_lim = u2 / (ONE + u4)
    if M_cut > ZERO:
        z = M_eff / M_cut
        z2 = z * z
        s_pos = z2 / (ONE + z2)
    else:
        s_pos = ONE
    return alpha_H * (ratio_ref * ratio_ref) * s_lim * s_pos * w_on


def backscattering_shape_ld(u, u_c_back=LD(2.5), w_back=LD(0.8), u_on=LD(1.2), du_on=LD(0.25)):
    if u <= ZERO:
        return ZERO
    d = (u - u_c_back) / w_back
    w_on = HALF * (ONE + np.tanh((u - u_on) / du_on))
    return np.exp(-d * d) * w_on


def make_backscatter_amp_ld(E_back_target, u_c_back=LD(2.5), w_back=LD(0.8), u_on=LD(1.2), du_on=LD(0.25), u_max_int=LD(7.0)):
    if E_back_target <= ZERO:
        return ZERO
    n_pts = 2001
    du = u_max_int / LD(n_pts - 1)
    integ = ZERO
    prev = backscattering_shape_ld(ZERO, u_c_back, w_back, u_on, du_on)
    for k in range(1, n_pts):
        cur = backscattering_shape_ld(du * LD(k), u_c_back, w_back, u_on, du_on)
        integ += HALF * du * (prev + cur)
        prev = cur
    return E_back_target / integ if integ > ZERO else ZERO


def integrate_u0_ld(
    v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
    ode_sub=32, r_floor=LD(1e-4),
):
    N_v = len(v_arr)
    dv = v_arr[1] - v_arr[0]
    inv_w2 = ONE / (w * w)

    def phi_v_at(vv):
        d = vv - v_c
        ph = amp * np.exp(-(d * d) * inv_w2)
        return ph * (-TWO * d * inv_w2)

    r_init = np.full(N_v, np.nan, dtype=LD)
    F_H_arr = np.zeros(N_v, dtype=LD)
    m_raw_arr = np.full(N_v, np.nan, dtype=LD)

    r_cur = LD(r0)
    rv_cur = HALF
    ru_cur = -HALF

    r_init[0] = r_cur
    m_raw_arr[0] = HALF * r_cur * (ONE + FOUR * ru_cur * rv_cur)
    F_H_arr[0] = ZERO

    M_0 = ZERO
    E_rad_exact_int = ZERO
    h = dv / LD(ode_sub)
    h2 = HALF * h
    h6 = h / SIX

    for j in range(1, N_v):
        v0 = v_arr[j - 1]
        for s in range(ode_sub):
            vs = v0 + h * LD(s)

            def rhs(vv, rr, rv, ru):
                r_s = rr if rr > r_floor else r_floor
                m_l = HALF * r_s * (ONE + FOUR * ru * rv)
                meff = m_l if m_l > ZERO else ZERO
                pv = phi_v_at(vv)
                fh = hawking_flux_F_ld(vv, meff, alpha_H, M_ref=M_0_ref, M_scale=M_scale, v_on=v_on, dv_on=dv_on, M_cut=M_cut)
                return rv, -r_s * (pv * pv) + fh / r_s, -(ru * rv + QUARTER) / r_s, (-TWO * ru) * fh

            k1r, k1v, k1u, fe1 = rhs(vs, r_cur, rv_cur, ru_cur)
            k2r, k2v, k2u, fe2 = rhs(vs + h2, r_cur + h2 * k1r, rv_cur + h2 * k1v, ru_cur + h2 * k1u)
            k3r, k3v, k3u, fe3 = rhs(vs + h2, r_cur + h2 * k2r, rv_cur + h2 * k2v, ru_cur + h2 * k2u)
            k4r, k4v, k4u, fe4 = rhs(vs + h, r_cur + h * k3r, rv_cur + h * k3v, ru_cur + h * k3u)

            r_cur += h6 * (k1r + TWO * k2r + TWO * k3r + k4r)
            rv_cur += h6 * (k1v + TWO * k2v + TWO * k3v + k4v)
            ru_cur += h6 * (k1u + TWO * k2u + TWO * k3u + k4u)
            E_rad_exact_int += h6 * (fe1 + TWO * fe2 + TWO * fe3 + fe4)
            if r_cur < r_floor:
                break
        if r_cur < r_floor:
            break
        m_loc = HALF * r_cur * (ONE + FOUR * ru_cur * rv_cur)
        r_init[j] = r_cur
        m_raw_arr[j] = m_loc
        meff_j = m_loc if m_loc > ZERO else ZERO
        F_H_arr[j] = hawking_flux_F_ld(v_arr[j], meff_j, alpha_H, M_ref=M_0_ref, M_scale=M_scale, v_on=v_on, dv_on=dv_on, M_cut=M_cut)
        if m_loc > M_0:
            M_0 = m_loc

    return {
        "r_init": r_init, "F_H_arr": F_H_arr, "m_raw_arr": m_raw_arr,
        "M_0": M_0, "E_rad_exact_int": E_rad_exact_int,
    }


def _factored_du_ld(arr, du_t, c_arr):
    n, m = arr.shape
    out_sc = np.full((n, m), np.nan, dtype=LD)
    inv_dut = ONE / du_t
    for i in range(1, n - 1):
        dc = TWO * (c_arr[i] - c_arr[i + 1])
        if dc > LD(600.0):
            dc = LD(600.0)
        elif dc < LD(-600.0):
            dc = LD(-600.0)
        hp_s = np.exp(dc)
        hp2 = hp_s * hp_s
        den = hp_s * (ONE + hp_s)
        out_sc[i] = (inv_dut / den) * (arr[i + 1] + (hp2 - ONE) * arr[i] - hp2 * arr[i - 1])
    return out_sc


def _factored_duu_ld(arr, du_t, c_arr):
    n, m = arr.shape
    out_sc = np.full((n, m), np.nan, dtype=LD)
    two_inv_dut2 = TWO / (du_t * du_t)
    for i in range(1, n - 1):
        dc = TWO * (c_arr[i] - c_arr[i + 1])
        if dc > LD(600.0):
            dc = LD(600.0)
        elif dc < LD(-600.0):
            dc = LD(-600.0)
        hp_s = np.exp(dc)
        den = hp_s * (ONE + hp_s)
        out_sc[i] = (two_inv_dut2 / den) * (arr[i + 1] - (ONE + hp_s) * arr[i] + hp_s * arr[i - 1])
    return out_sc


def _med(lst):
    if not lst:
        return float("nan")
    arr = np.concatenate(lst).astype(np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else float("nan")


def _p95(lst):
    if not lst:
        return float("nan")
    arr = np.concatenate(lst).astype(np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, 95)) if len(arr) else float("nan")


def solve_evap_mm_ld(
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
    ode_sub=32,
    max_iter=40,
    tol=1e-17,
    c_rate_limit_phys=6.25,
    v_probe=48.0,
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
):
    t0 = time.time()
    v_max_l = LD(v_max); du_t = LD(du_tilde_0); r0_l = LD(r0); amp_l = LD(amp)
    v_c_l = LD(v_c); w_l = LD(w); Kc_l = LD(K_crit); beta_l = LD(beta_LC)
    aH_l = LD(alpha_H); Ms_l = LD(M_scale); Mc_l = LD(M_cut); von_l = LD(v_on); dvon_l = LD(dv_on)
    eta_l = LD(eta_back); rf_l = LD(r_floor); rc_l = LD(r_ceil); sc_l = LD(sigma_clip)
    tol_l = LD(tol)

    dv = v_max_l / LD(N_v - 1)
    v_arr = np.array([dv * LD(j) for j in range(N_v)], dtype=LD)
    s0 = np.zeros(N_v, dtype=LD)
    p0 = amp_l * np.exp(-((v_arr - v_c_l) / w_l) ** 2)

    ref_data = integrate_u0_ld(v_arr, r0_l, amp_l, v_c_l, w_l, ZERO, LD(3.0), Ms_l, von_l, dvon_l, Mc_l, ode_sub=ode_sub, r_floor=rf_l)
    u0_data = integrate_u0_ld(v_arr, r0_l, amp_l, v_c_l, w_l, aH_l, ref_data["M_0"], Ms_l, von_l, dvon_l, Mc_l, ode_sub=ode_sub, r_floor=rf_l)
    r_init = u0_data["r_init"]
    F_H_arr = u0_data["F_H_arr"]
    E_rad_exact = u0_data["E_rad_exact_int"]

    E_back_target = eta_l * E_rad_exact if (eta_l > ZERO and E_rad_exact > ZERO) else ZERO
    A_back = make_backscatter_amp_ld(E_back_target)

    def F_back_at(uu):
        return A_back * backscattering_shape_ld(uu) if A_back > ZERO else ZERO

    Lambda_max = beta_l * np.sqrt(Kc_l * LD(0.375))
    inv_Kc = ONE / Kc_l
    exp_lo, exp_hi = -TWO * sc_l, TWO * sc_l

    def rhs_cell(rc, stc, ruc, rvc, phuc, phvc):
        rc_safe = rc if rc > rf_l else rf_l
        two_s = TWO * stc
        if two_s > exp_hi:
            two_s = exp_hi
        elif two_s < exp_lo:
            two_s = exp_lo
        om2 = np.exp(two_s)
        rurv = ruc * rvc
        m_loc = HALF * rc_safe * (ONE + FOUR * rurv / om2)
        if abs(m_loc) > LD(1e100):
            return None
        r2 = rc_safe * rc_safe
        K_loc = LD(48.0) * (m_loc * m_loc) / (r2 * r2 * r2)
        x = K_loc * inv_Kc
        if x > LD(1e10):
            x = LD(1e10)
        x2 = x * x
        sw = x2 / (ONE + x2)
        Ge = ONE - sw
        Le = Lambda_max * sw
        inv_r = ONE / rc_safe
        r_uv = -(rurv + QUARTER * om2) * inv_r + QUARTER * om2 * rc_safe * Le
        s_uv = (rurv + QUARTER * om2) * (inv_r * inv_r) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) * inv_r
        return r_uv, s_uv, p_uv, m_loc, K_loc

    max_picard_it = 0
    max_picard_err = 0.0
    unconverged_cells = 0

    def diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_s, dv_s):
        nonlocal max_picard_it, max_picard_err, unconverged_cells
        br = r10 + r01 - r00
        if br < rf_l or br > rc_l:
            return None
        bs = st10 + st01 - st00
        bp = p10 + p01 - p00
        r11, st11, p11 = br, bs, bp
        area = du_s * dv_s
        hinv_du = HALF / du_s
        hinv_dv = HALF / dv_s
        r_d = r10 - r00; r_v0 = r01 - r00
        p_d = p10 - p00; p_v0 = p01 - p00
        r_s3 = r00 + r10 + r01; s_s3 = st00 + st10 + st01

        converged = False
        err = ZERO
        for it in range(max_iter):
            r_avg = QUARTER * (r_s3 + r11)
            if r_avg < rf_l:
                r_avg = rf_l
            st_avg = QUARTER * (s_s3 + st11)
            ru = (r_d + (r11 - r01)) * hinv_du
            rv = (r_v0 + (r11 - r10)) * hinv_dv
            pu = (p_d + (p11 - p01)) * hinv_du
            pv = (p_v0 + (p11 - p10)) * hinv_dv
            out = rhs_cell(r_avg, st_avg, ru, rv, pu, pv)
            if out is None:
                return None
            r_uv, s_uv, p_uv, m_loc, K_loc = out
            rn = br + area * r_uv
            sn = bs + area * s_uv
            pn = bp + area * p_uv
            if not (np.isfinite(rn) and np.isfinite(sn) and np.isfinite(pn)):
                return None
            if sn > sc_l:
                sn = sc_l
            elif sn < -sc_l:
                sn = -sc_l
            if it >= 16:
                r11u = HALF * (r11 + rn); s11u = HALF * (st11 + sn); p11u = HALF * (p11 + pn)
            else:
                r11u, s11u, p11u = rn, sn, pn
            err = max(abs(r11u - r11), abs(s11u - st11), abs(p11u - p11))
            r11, st11, p11 = r11u, s11u, p11u
            if err < tol_l:
                converged = True
                if it + 1 > max_picard_it:
                    max_picard_it = it + 1
                break
        if not converged:
            unconverged_cells += 1
        ef = float(err)
        if ef > max_picard_err:
            max_picard_err = ef
        if r11 < rf_l or r11 > rc_l:
            return None
        return r11, st11, p11, m_loc, K_loc, converged

    r_rows = [r_init]; sig_rows = [s0]; phi_rows = [p0]
    u_phys = [ZERO]; du_exact = [ZERO]; c_gauge = [ZERO]; F_back_rows = [ZERO]

    r_v0_cur = r0_l; ru_v0_cur = -HALF
    crashed = False
    r_min = LD(1e100); K_max = ZERO
    substep_triggers = 0
    lim = LD(c_rate_limit_phys) * du_t
    n_bsub = 32

    for i in range(1, max_rows):
        rp, sp, pp = r_rows[-1], sig_rows[-1], phi_rows[-1]
        vp = np.where(np.isfinite(rp) & np.isfinite(sp))[0]
        if len(vp) < 2:
            break
        c_target = np.max(sp[vp])
        c_prev = c_gauge[-1]
        dc = c_target - c_prev
        if dc > lim:
            dc = lim
        elif dc < -lim:
            dc = -lim
        c_i = c_prev + dc
        if c_i < ZERO:
            c_i = ZERO

        du_i = du_t * np.exp(-TWO * (c_i if c_i < LD(300.0) else LD(300.0)))
        u_prev = u_phys[-1]
        u_next = u_prev + du_i

        hu = du_i / LD(n_bsub)
        hu2 = HALF * hu; hu6 = hu / SIX
        rb, rub = r_v0_cur, ru_v0_cur
        for sb in range(n_bsub):
            us = u_prev + hu * LD(sb)
            def rhs_b(uu, rr, ru):
                r_s = rr if rr > rf_l else rf_l
                return ru, -F_back_at(uu) / r_s
            k1r, k1u = rhs_b(us, rb, rub)
            k2r, k2u = rhs_b(us + hu2, rb + hu2 * k1r, rub + hu2 * k1u)
            k3r, k3u = rhs_b(us + hu2, rb + hu2 * k2r, rub + hu2 * k2u)
            k4r, k4u = rhs_b(us + hu, rb + hu * k3r, rub + hu * k3u)
            rb += hu6 * (k1r + TWO * k2r + TWO * k3r + k4r)
            rub += hu6 * (k1u + TWO * k2u + TWO * k3u + k4u)
        if rb < rf_l:
            break
        r_v0_cur, ru_v0_cur = rb, rub
        fb_next = F_back_at(u_next)

        stp = sp - c_i
        rc = np.full(N_v, np.nan, dtype=LD)
        stc = np.full(N_v, np.nan, dtype=LD)
        pc = np.full(N_v, np.nan, dtype=LD)
        rc[0], stc[0], pc[0] = r_v0_cur, -c_i, ZERO

        row_hit_ceil = False
        for j in range(1, N_v):
            r00, r10, r01 = rp[j - 1], rc[j - 1], rp[j]
            if np.isnan(r00) or np.isnan(r10) or np.isnan(r01):
                break
            res = diamond_step(r00, r10, r01, stp[j - 1], stc[j - 1], stp[j], pp[j - 1], pc[j - 1], pp[j], du_t, dv)
            if (res is None or not res[5]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_s, dv_s = du_t / LD(ns), dv / LD(ns)
                sr = np.zeros((ns + 1, ns + 1), dtype=LD)
                ss = np.zeros((ns + 1, ns + 1), dtype=LD)
                sp_s = np.zeros((ns + 1, ns + 1), dtype=LD)
                for a in range(ns + 1):
                    fa = LD(a) / LD(ns); omf = ONE - fa
                    sr[a, 0] = omf * r00 + fa * r10; ss[a, 0] = omf * stp[j - 1] + fa * stc[j - 1]; sp_s[a, 0] = omf * pp[j - 1] + fa * pc[j - 1]
                    sr[0, a] = omf * r00 + fa * r01; ss[0, a] = omf * stp[j - 1] + fa * stp[j]; sp_s[0, a] = omf * pp[j - 1] + fa * pp[j]
                ok = True
                K_loc = ZERO
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sres = diamond_step(sr[a - 1, b - 1], sr[a, b - 1], sr[a - 1, b], ss[a - 1, b - 1], ss[a, b - 1], ss[a - 1, b], sp_s[a - 1, b - 1], sp_s[a, b - 1], sp_s[a - 1, b], du_s, dv_s)
                        if sres is None:
                            ok = False; break
                        sr[a, b], ss[a, b], sp_s[a, b], _, K_loc, _ = sres
                    if not ok:
                        break
                if not ok:
                    if r10 > HALF * rc_l or r01 > HALF * rc_l:
                        row_hit_ceil = True; break
                    crashed = True; break
                r11, st11, p11 = sr[ns, ns], ss[ns, ns], sp_s[ns, ns]
            elif res is None:
                if r10 > HALF * rc_l or r01 > HALF * rc_l:
                    row_hit_ceil = True; break
                crashed = True; break
            else:
                r11, st11, p11, _, K_loc, _ = res
            rc[j], stc[j], pc[j] = r11, st11, p11
            if r11 < r_min:
                r_min = r11
            if K_loc > K_max:
                K_max = K_loc
        if crashed:
            break

        r_rows.append(rc); sig_rows.append(stc + c_i); phi_rows.append(pc)
        u_phys.append(u_next); du_exact.append(du_i); c_gauge.append(c_i); F_back_rows.append(fb_next)
        if row_hit_ceil and np.sum(np.isfinite(rc)) < 10:
            break

    r_arr = np.array(r_rows, dtype=LD)
    s_arr = np.array(sig_rows, dtype=LD)
    p_arr = np.array(phi_rows, dtype=LD)
    c_arr = np.array(c_gauge, dtype=LD)
    fb_arr = np.array(F_back_rows, dtype=LD)
    n_rows = r_arr.shape[0]

    # Remnant invariants at v_probe
    r_slice = np.full(n_rows, np.nan)
    s_slice = np.full(n_rows, np.nan)
    rv_slice = np.full(n_rows, np.nan)
    vf = v_arr.astype(np.float64)
    for i in range(n_rows):
        ok = np.isfinite(r_arr[i])
        if np.sum(ok) < 4:
            continue
        vx = vf[ok]
        if v_probe < vx[0] or v_probe > vx[-1]:
            continue
        cs_r = CubicSpline(vx, r_arr[i, ok].astype(np.float64))
        cs_s = CubicSpline(vx, s_arr[i, ok].astype(np.float64))
        r_slice[i] = float(cs_r(v_probe))
        s_slice[i] = float(cs_s(v_probe))
        rv_slice[i] = float(cs_r(v_probe, 1))
    core_r_vals, core_m_vals, core_K_vals = [], [], []
    for i in range(1, n_rows - 1):
        if not (np.isfinite(r_slice[i - 1]) and np.isfinite(r_slice[i]) and np.isfinite(r_slice[i + 1])):
            continue
        hm, hp = float(du_exact[i]), float(du_exact[i + 1])
        if hm <= 1e-300 or hp <= 1e-300:
            continue
        r_u_sl = (hm * hm * r_slice[i + 1] + (hp * hp - hm * hm) * r_slice[i] - hp * hp * r_slice[i - 1]) / (hm * hp * (hm + hp))
        om2 = math.exp(max(-80.0, min(80.0, 2.0 * s_slice[i])))
        rc_s = max(r_slice[i], r_floor)
        m_loc = 0.5 * rc_s * (1.0 + 4.0 * r_u_sl * rv_slice[i] / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_s ** 6)
        if rc_s < 2.0:
            core_r_vals.append(rc_s); core_m_vals.append(m_loc); core_K_vals.append(K_loc)
    r_core_end = float(core_r_vals[-1]) if core_r_vals else float("nan")
    m_core_end = float(core_m_vals[-1]) if core_m_vals else float("nan")
    K_core_end = float(core_K_vals[-1]) if core_K_vals else float("nan")

    # Longdouble covariant Bianchi diagnostics
    r_v = np.full((n_rows, N_v), np.nan, dtype=LD)
    r_vv = np.full((n_rows, N_v), np.nan, dtype=LD)
    s_v = np.full((n_rows, N_v), np.nan, dtype=LD)
    p_v = np.full((n_rows, N_v), np.nan, dtype=LD)
    r_v[:, 1:-1] = (r_arr[:, 2:] - r_arr[:, :-2]) / (TWO * dv)
    r_vv[:, 1:-1] = (r_arr[:, 2:] - TWO * r_arr[:, 1:-1] + r_arr[:, :-2]) / (dv * dv)
    s_v[:, 1:-1] = (s_arr[:, 2:] - s_arr[:, :-2]) / (TWO * dv)
    p_v[:, 1:-1] = (p_arr[:, 2:] - p_arr[:, :-2]) / (TWO * dv)

    r_u_sc = _factored_du_ld(r_arr, du_t, c_arr)
    r_uu_sc = _factored_duu_ld(r_arr, du_t, c_arr)
    s_u_sc = _factored_du_ld(s_arr, du_t, c_arr)
    p_u_sc = _factored_du_ld(p_arr, du_t, c_arr)

    su2 = np.exp(-FOUR * np.minimum(c_arr, LD(150.0)))
    om2_sc = np.exp(np.clip(TWO * (s_arr - c_arr[:, None]), exp_lo, exp_hi))
    r_safe = np.maximum(r_arr, rf_l)
    m_g = HALF * r_safe * (ONE + FOUR * r_u_sc * r_v / om2_sc)
    K_g = LD(48.0) * (m_g * m_g) / (r_safe ** 6)
    x_g = np.minimum(np.maximum(ZERO, K_g) * inv_Kc, LD(1e10))
    x2_g = x_g * x_g
    sw_g = x2_g / (ONE + x2_g)
    Ge_g = ONE - sw_g
    Le_g = Lambda_max * sw_g

    Cv_bare = r_vv - TWO * s_v * r_v + r_safe * Ge_g * p_v * p_v - F_H_arr[None, :] / r_safe
    Cu_sc = r_uu_sc - TWO * s_u_sc * r_u_sc + r_safe * Ge_g * p_u_sc * p_u_sc + (fb_arr * su2)[:, None] / r_safe
    rCv = r_safe * Cv_bare
    rCu_sc = r_safe * Cu_sc

    dGe_v = np.full((n_rows, N_v), np.nan, dtype=LD)
    dLe_v = np.full((n_rows, N_v), np.nan, dtype=LD)
    dGe_v[:, 1:-1] = (Ge_g[:, 2:] - Ge_g[:, :-2]) / (TWO * dv)
    dLe_v[:, 1:-1] = (Le_g[:, 2:] - Le_g[:, :-2]) / (TWO * dv)
    dGe_u_sc = _factored_du_ld(Ge_g, du_t, c_arr)
    dLe_u_sc = _factored_du_ld(Le_g, du_t, c_arr)
    d_u_rCv_sc = _factored_du_ld(rCv, du_t, c_arr)
    d_v_rCu_sc = np.full((n_rows, N_v), np.nan, dtype=LD)
    d_v_rCu_sc[:, 1:-1] = (rCu_sc[:, 2:] - rCu_sc[:, :-2]) / (TWO * dv)

    fvG = (r_safe ** 2) * (p_v ** 2) * dGe_u_sc
    fvL = QUARTER * om2_sc * (r_safe ** 2) * dLe_v
    fv = fvG + fvL
    fuG = (r_safe ** 2) * (p_u_sc ** 2) * dGe_v
    fuL = QUARTER * om2_sc * (r_safe ** 2) * dLe_u_sc
    fu = fuG + fuL

    Sv_int = np.full((n_rows, N_v), np.nan, dtype=LD)
    Sv_int[1, :] = np.where(np.isfinite(rCv[1, :]), rCv[1, :], np.nan)
    for i in range(2, n_rows - 1):
        ok = np.isfinite(Sv_int[i - 1]) & np.isfinite(fv[i - 1]) & np.isfinite(fv[i])
        ratio_prev = np.exp(TWO * (c_arr[i - 1] - c_arr[i]))
        Sv_int[i, ok] = Sv_int[i - 1, ok] + HALF * du_t * (ratio_prev * fv[i - 1, ok] + fv[i, ok])
        new_ok = (~np.isfinite(Sv_int[i - 1])) & np.isfinite(rCv[i])
        Sv_int[i, new_ok] = rCv[i, new_ok]

    Su_int = np.full((n_rows, N_v), np.nan, dtype=LD)
    Su_int[:, 1] = np.where(np.isfinite(rCu_sc[:, 1]), rCu_sc[:, 1], np.nan)
    for j in range(2, N_v - 1):
        ok = np.isfinite(Su_int[:, j - 1]) & np.isfinite(fu[:, j - 1]) & np.isfinite(fu[:, j])
        Su_int[ok, j] = Su_int[ok, j - 1] + HALF * dv * (fu[ok, j - 1] + fu[ok, j])
        new_ok = (~np.isfinite(Su_int[:, j - 1])) & np.isfinite(rCu_sc[:, j])
        Su_int[new_ok, j] = rCu_sc[new_ok, j]

    bu_diff_all, bv_diff_all = [], []
    bu_diff_core, bv_diff_core = [], []
    bu_int_all, bv_int_all = [], []
    bu_int_ext, bv_int_ext = [], []
    bu_int_core, bv_int_core = [], []
    fl_reg = LD(1e-6)

    for i in range(2, n_rows - 2):
        rc_i = r_safe[i, 2:-2]
        K_i = K_g[i, 2:-2]
        lv = d_u_rCv_sc[i, 2:-2]; gv = fvG[i, 2:-2]; lv2 = fvL[i, 2:-2]
        lu = d_v_rCu_sc[i, 2:-2]; gu = fuG[i, 2:-2]; lu2 = fuL[i, 2:-2]
        ok_d = np.isfinite(lv) & np.isfinite(gv) & np.isfinite(lv2) & np.isfinite(lu) & np.isfinite(gu) & np.isfinite(lu2)
        if np.any(ok_d):
            dv_d = np.abs(lv[ok_d]) + np.abs(gv[ok_d]) + np.abs(lv2[ok_d]) + fl_reg
            du_d = np.abs(lu[ok_d]) + np.abs(gu[ok_d]) + np.abs(lu2[ok_d]) + fl_reg
            bv_c = np.abs(lv[ok_d] - (gv[ok_d] + lv2[ok_d])) / dv_d
            bu_c = np.abs(lu[ok_d] - (gu[ok_d] + lu2[ok_d])) / du_d
            bv_diff_all.append(bv_c); bu_diff_all.append(bu_c)
            mc = rc_i[ok_d] < TWO
            if np.any(mc):
                bv_diff_core.append(bv_c[mc]); bu_diff_core.append(bu_c[mc])

        sv_i = (np.abs(r_vv[i, 2:-2]) + np.abs(TWO * s_v[i, 2:-2] * r_v[i, 2:-2])
                + np.abs(rc_i * Ge_g[i, 2:-2] * p_v[i, 2:-2] ** 2)
                + np.abs(F_H_arr[2:-2] / rc_i) + np.abs(Sv_int[i, 2:-2] / rc_i)) + fl_reg
        Cv_c = (rCv[i, 2:-2] - Sv_int[i, 2:-2]) / rc_i
        su_i = (np.abs(r_uu_sc[i, 2:-2]) + np.abs(TWO * s_u_sc[i, 2:-2] * r_u_sc[i, 2:-2])
                + np.abs(rc_i * Ge_g[i, 2:-2] * p_u_sc[i, 2:-2] ** 2)
                + np.abs(fb_arr[i] * su2[i] / rc_i) + np.abs(Su_int[i, 2:-2] / rc_i)) + fl_reg
        Cu_c = (rCu_sc[i, 2:-2] - Su_int[i, 2:-2]) / rc_i
        ok_v = np.isfinite(Cv_c) & np.isfinite(sv_i)
        ok_u = np.isfinite(Cu_c) & np.isfinite(su_i)
        if np.any(ok_v):
            nv = np.abs(Cv_c[ok_v]) / sv_i[ok_v]
            bv_int_all.append(nv)
            me = (rc_i[ok_v] > LD(3.0)) & (K_i[ok_v] < LD(1e-2))
            if np.any(me):
                bv_int_ext.append(nv[me])
            mc = rc_i[ok_v] < TWO
            if np.any(mc):
                bv_int_core.append(nv[mc])
        if np.any(ok_u):
            nu = np.abs(Cu_c[ok_u]) / su_i[ok_u]
            bu_int_all.append(nu)
            me = (rc_i[ok_u] > LD(3.0)) & (K_i[ok_u] < LD(1e-2))
            if np.any(me):
                bu_int_ext.append(nu[me])
            mc = rc_i[ok_u] < TWO
            if np.any(mc):
                bu_int_core.append(nu[mc])

    return {
        "N_v": int(N_v),
        "du_tilde_0": float(du_tilde_0),
        "rows_taken": int(n_rows),
        "tol": float(tol),
        "precision": "longdouble80",
        "max_picard_it": int(max_picard_it),
        "unconverged_cells": int(unconverged_cells),
        "max_picard_err": float(max_picard_err),
        "substep_triggers": int(substep_triggers),
        "r_min": float(r_min),
        "r_core_end": r_core_end,
        "m_core_end": m_core_end,
        "K_core_end": K_core_end,
        "K_max": float(K_max),
        "B_u_diff_cov_all": _med(bu_diff_all),
        "B_v_diff_cov_all": _med(bv_diff_all),
        "B_u_diff_cov_core": _med(bu_diff_core),
        "B_v_diff_cov_core": _med(bv_diff_core),
        "B_u_diff_cov_core_p95": _p95(bu_diff_core),
        "B_v_diff_cov_core_p95": _p95(bv_diff_core),
        "B_u_int_cov_all": _med(bu_int_all),
        "B_v_int_cov_all": _med(bv_int_all),
        "B_u_int_cov_ext": _med(bu_int_ext),
        "B_v_int_cov_ext": _med(bv_int_ext),
        "B_u_int_cov_core": _med(bu_int_core),
        "B_v_int_cov_core": _med(bv_int_core),
        "B_u_int_cov_core_p95": _p95(bu_int_core),
        "B_v_int_cov_core_p95": _p95(bv_int_core),
        "crashed": bool(crashed),
        "elapsed_s": float(time.time() - t0),
    }


if __name__ == "__main__":
    print("Quick N_v=100 test (longdouble 80-bit)...")
    r = solve_evap_mm_ld(N_v=100, du_tilde_0=0.32, max_rows=250, tol=1e-17)
    for k in [
        "B_u_diff_cov_all", "B_v_diff_cov_all", "B_u_diff_cov_core", "B_v_diff_cov_core",
        "B_u_int_cov_all", "B_v_int_cov_all", "B_u_int_cov_ext", "B_v_int_cov_ext",
        "B_u_int_cov_core", "B_v_int_cov_core",
        "r_min", "r_core_end", "m_core_end", "K_core_end",
        "max_picard_it", "unconverged_cells", "max_picard_err", "substep_triggers", "elapsed_s",
    ]:
        print(f"  {k:24s}: {r[k]}")
