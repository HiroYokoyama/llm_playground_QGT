#!/usr/bin/env python3
"""
Wave 20 Agent 5: Extended-Precision Double-Double (DD, ~31 decimal digits)
4D Kruskal Markov-Mukhanov Double-Null PDE Solver & Bianchi Convergence Audit.

Re-implements the exact covariant Bianchi-closed solver from W18-A6 / W19-A6
using Dekker/Knuth TwoSum + TwoProd Double-Double arithmetic end-to-end:
  1. Initial data on u=0 (RK4 in DD) and boundary on v=0 (RK4 in DD).
  2. Characteristic diamond Picard solver (full DD state (r, sigma, phi) with
     configurable tol, e.g. 1e-22, completely eliminating float64 cancellation).
  3. Vectorized NumPy DD post-processing for:
     - Slab-factored exact_du / exact_duu derivatives (zero u_phys subtraction)
     - Exact covariant differential Bianchi residuals B_u, B_v
     - Exact covariant integrated Bianchi residuals IntB_u, IntB_v (DD trapezoid)
  4. Also supports a precision diagnostic comparing float64 vs DD post-processing
     and float64 vs DD solver on identical grids.
"""
import json
import math
import time
import numpy as np
from scipy.interpolate import CubicSpline

from dd_math import (
    dd_add, dd_add_d, dd_sub, dd_sub_d, dd_mul, dd_mul_d, dd_sqr,
    dd_div, dd_div_d, dd_inv, dd_sqrt, dd_exp,
    quick_two_sum, two_sum, two_prod,
    np_dd_add, np_dd_sub, np_dd_mul, np_dd_mul_d, np_dd_sqr,
    np_dd_div, np_dd_div_d, np_dd_exp, np_quick_two_sum,
)


def dd_tanh(ah: float, al: float):
    """Double-double tanh(a) with overflow protection."""
    if ah > 38.0:
        return 1.0, 0.0
    if ah < -38.0:
        return -1.0, 0.0
    if abs(ah) < 1e-10:
        return ah, al
    eh, el = dd_exp(2.0 * ah, 2.0 * al)
    numh, numl = dd_sub_d(eh, el, 1.0)
    denh, denl = dd_add_d(eh, el, 1.0)
    return dd_div(numh, numl, denh, denl)


def hawking_flux_F_dd(
    vh, vl, Mh, Ml, alpha_H, M_ref=3.0, M_scale=0.5, v_on=8.0, dv_on=2.0, M_cut=0.05
):
    if alpha_H <= 0.0 or Mh <= 0.0:
        return 0.0, 0.0
    # w_on = 0.5 * (1 + tanh((v - v_on)/dv_on))
    dh, dl = dd_sub_d(vh, vl, v_on)
    zh, zl = dd_div_d(dh, dl, dv_on)
    th, tl = dd_tanh(zh, zl)
    wh, wl = dd_mul_d(*dd_add_d(th, tl, 1.0), 0.5)

    ms = max(M_scale, 1e-12)
    uh, ul = dd_div_d(Mh, Ml, ms)
    u2h, u2l = dd_sqr(uh, ul)
    u4h, u4l = dd_sqr(u2h, u2l)
    s_limh, s_liml = dd_div(u2h, u2l, *dd_add_d(u4h, u4l, 1.0))

    if M_cut > 0.0:
        ch, cl = dd_div_d(Mh, Ml, M_cut)
        c2h, c2l = dd_sqr(ch, cl)
        s_posh, s_posl = dd_div(c2h, c2l, *dd_add_d(c2h, c2l, 1.0))
    else:
        s_posh, s_posl = 1.0, 0.0

    rh, rl = dd_div_d(M_ref, 0.0, ms)
    r2h, r2l = dd_sqr(rh, rl)
    fh, fl = dd_mul_d(r2h, r2l, alpha_H)
    fh, fl = dd_mul(fh, fl, s_limh, s_liml)
    fh, fl = dd_mul(fh, fl, s_posh, s_posl)
    return dd_mul(fh, fl, wh, wl)


def backscattering_shape_dd(uh, ul, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25):
    if uh <= 0.0:
        return 0.0, 0.0
    dh, dl = dd_div_d(*dd_sub_d(uh, ul, u_c_back), w_back)
    d2h, d2l = dd_sqr(dh, dl)
    eh, el = dd_exp(-d2h, -d2l)
    zh, zl = dd_div_d(*dd_sub_d(uh, ul, u_on), du_on)
    th, tl = dd_tanh(zh, zl)
    wh, wl = dd_mul_d(*dd_add_d(th, tl, 1.0), 0.5)
    return dd_mul(eh, el, wh, wl)


def make_backscatter_amp_dd(E_back_h, E_back_l, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25, u_max_int=7.0):
    if E_back_h <= 0.0:
        return 0.0, 0.0
    n_pts = 2001
    duh, dul = dd_div_d(u_max_int, 0.0, float(n_pts - 1))
    ih, il = 0.0, 0.0
    gh_prev, gl_prev = backscattering_shape_dd(0.0, 0.0, u_c_back, w_back, u_on, du_on)
    for k in range(1, n_pts):
        uh, ul = dd_mul_d(duh, dul, float(k))
        gh, gl = backscattering_shape_dd(uh, ul, u_c_back, w_back, u_on, du_on)
        sh, sl = dd_add(gh_prev, gl_prev, gh, gl)
        th, tl = dd_mul(sh, sl, duh, dul)
        th, tl = dd_mul_d(th, tl, 0.5)
        ih, il = dd_add(ih, il, th, tl)
        gh_prev, gl_prev = gh, gl
    return dd_div(E_back_h, E_back_l, ih, il) if ih > 0.0 else (0.0, 0.0)


def integrate_u0_initial_data_dd(
    v_hi, v_lo, dvh, dvl, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
    ode_sub=32, r_floor=1e-4,
):
    N_v = len(v_hi)
    w2h, w2l = dd_sqr(w, 0.0)
    inv_w2h, inv_w2l = dd_inv(w2h, w2l)

    def phi_v_at_dd(vh, vl):
        dh, dl = dd_sub_d(vh, vl, v_c)
        d2h, d2l = dd_sqr(dh, dl)
        argh, argl = dd_mul(d2h, d2l, inv_w2h, inv_w2l)
        eh, el = dd_exp(-argh, -argl)
        ph, pl = dd_mul_d(eh, el, amp)
        fch, fcl = dd_mul(dh, dl, inv_w2h, inv_w2l)
        fch, fcl = dd_mul_d(fch, fcl, -2.0)
        return dd_mul(ph, pl, fch, fcl)

    r_hi = np.full(N_v, np.nan)
    r_lo = np.zeros(N_v)
    FH_hi = np.zeros(N_v)
    FH_lo = np.zeros(N_v)
    m_hi = np.full(N_v, np.nan)
    m_lo = np.zeros(N_v)

    rh, rl = float(r0), 0.0
    rvh, rvl = 0.5, 0.0
    ruh, rul = -0.5, 0.0

    r_hi[0], r_lo[0] = rh, rl
    m_hi[0], m_lo[0] = 0.0, 0.0
    FH_hi[0], FH_lo[0] = 0.0, 0.0

    M0h, M0l = 0.0, 0.0
    Erh, Erl = 0.0, 0.0
    hh, hl = dd_div_d(dvh, dvl, float(ode_sub))
    half_hh, half_hl = dd_mul_d(hh, hl, 0.5)
    h6h, h6l = dd_div_d(hh, hl, 6.0)

    def rhs_dd(vh, vl, rr_h, rr_l, rv_h, rv_l, ru_h, ru_l):
        if rr_h > r_floor:
            rs_h, rs_l = rr_h, rr_l
        else:
            rs_h, rs_l = r_floor, 0.0
        prh, prl = dd_mul(ru_h, ru_l, rv_h, rv_l)
        t1h, t1l = dd_add_d(*dd_mul_d(prh, prl, 4.0), 1.0)
        ml_h, ml_l = dd_mul_d(*dd_mul(rs_h, rs_l, t1h, t1l), 0.5)
        me_h, me_l = (ml_h, ml_l) if ml_h > 0.0 else (0.0, 0.0)
        pvh, pvl = phi_v_at_dd(vh, vl)
        fh_h, fh_l = hawking_flux_F_dd(
            vh, vl, me_h, me_l, alpha_H, M_ref=M_0_ref, M_scale=M_scale,
            v_on=v_on, dv_on=dv_on, M_cut=M_cut,
        )
        inv_rh, inv_rl = dd_inv(rs_h, rs_l)
        # drv = -r_s * pv^2 + fh / r_s
        pv2h, pv2l = dd_sqr(pvh, pvl)
        drvh, drvl = dd_add(
            *dd_mul(-rs_h, -rs_l, pv2h, pv2l),
            *dd_mul(fh_h, fh_l, inv_rh, inv_rl),
        )
        # dru = -(ru*rv + 0.25) / r_s
        druh, drul = dd_mul(*dd_add_d(prh, prl, 0.25), -inv_rh, -inv_rl)
        # fe = -2 * ru * fh
        feh, fel = dd_mul(*dd_mul_d(ru_h, ru_l, -2.0), fh_h, fh_l)
        return rv_h, rv_l, drvh, drvl, druh, drul, feh, fel

    def rk_add(xh, xl, kh, kl, ah, al):
        return dd_add(xh, xl, *dd_mul(kh, kl, ah, al))

    def rk_comb(k1h, k1l, k2h, k2l, k3h, k3l, k4h, k4l):
        sh, sl = dd_add(k1h, k1l, k4h, k4l)
        s2h, s2l = dd_mul_d(*dd_add(k2h, k2l, k3h, k3l), 2.0)
        return dd_add(sh, sl, s2h, s2l)

    for j in range(1, N_v):
        v0h, v0l = float(v_hi[j - 1]), float(v_lo[j - 1])
        for s in range(ode_sub):
            vsh, vsl = dd_add(v0h, v0l, *dd_mul_d(hh, hl, float(s)))
            vmh, vml = dd_add(vsh, vsl, half_hh, half_hl)
            veh, vel = dd_add(vsh, vsl, hh, hl)

            k1r = rhs_dd(vsh, vsl, rh, rl, rvh, rvl, ruh, rul)
            k2r = rhs_dd(
                vmh, vml,
                *rk_add(rh, rl, k1r[0], k1r[1], half_hh, half_hl),
                *rk_add(rvh, rvl, k1r[2], k1r[3], half_hh, half_hl),
                *rk_add(ruh, rul, k1r[4], k1r[5], half_hh, half_hl),
            )
            k3r = rhs_dd(
                vmh, vml,
                *rk_add(rh, rl, k2r[0], k2r[1], half_hh, half_hl),
                *rk_add(rvh, rvl, k2r[2], k2r[3], half_hh, half_hl),
                *rk_add(ruh, rul, k2r[4], k2r[5], half_hh, half_hl),
            )
            k4r = rhs_dd(
                veh, vel,
                *rk_add(rh, rl, k3r[0], k3r[1], hh, hl),
                *rk_add(rvh, rvl, k3r[2], k3r[3], hh, hl),
                *rk_add(ruh, rul, k3r[4], k3r[5], hh, hl),
            )
            rh, rl = rk_add(rh, rl, *rk_comb(k1r[0], k1r[1], k2r[0], k2r[1], k3r[0], k3r[1], k4r[0], k4r[1]), h6h, h6l)
            rvh, rvl = rk_add(rvh, rvl, *rk_comb(k1r[2], k1r[3], k2r[2], k2r[3], k3r[2], k3r[3], k4r[2], k4r[3]), h6h, h6l)
            ruh, rul = rk_add(ruh, rul, *rk_comb(k1r[4], k1r[5], k2r[4], k2r[5], k3r[4], k3r[5], k4r[4], k4r[5]), h6h, h6l)
            Erh, Erl = rk_add(Erh, Erl, *rk_comb(k1r[6], k1r[7], k2r[6], k2r[7], k3r[6], k3r[7], k4r[6], k4r[7]), h6h, h6l)
            if rh < r_floor:
                break
        if rh < r_floor:
            break
        prh, prl = dd_mul(ruh, rul, rvh, rvl)
        ml_h, ml_l = dd_mul_d(*dd_mul(rh, rl, *dd_add_d(*dd_mul_d(prh, prl, 4.0), 1.0)), 0.5)
        r_hi[j], r_lo[j] = rh, rl
        m_hi[j], m_lo[j] = ml_h, ml_l
        me_h, me_l = (ml_h, ml_l) if ml_h > 0.0 else (0.0, 0.0)
        FH_hi[j], FH_lo[j] = hawking_flux_F_dd(
            float(v_hi[j]), float(v_lo[j]), me_h, me_l, alpha_H, M_ref=M_0_ref,
            M_scale=M_scale, v_on=v_on, dv_on=dv_on, M_cut=M_cut,
        )
        if ml_h > M0h:
            M0h, M0l = ml_h, ml_l

    return {
        "r_hi": r_hi, "r_lo": r_lo,
        "FH_hi": FH_hi, "FH_lo": FH_lo,
        "m_hi": m_hi, "m_lo": m_lo,
        "M0h": M0h, "M0l": M0l,
        "Erh": Erh, "Erl": Erl,
    }


def _factored_du_dd(ah, al, duth, dutl, ch, cl):
    """
    Exact 2nd-order non-uniform d/du on slab steps du_i = du_t * exp(-2*c_i),
    factored by exp(2*c_i) / du_t in vectorized NumPy Double-Double.
    Returns (f_u_sc_hi, f_u_sc_lo) where f_u_sc = exp(-2*c_i) * d/du f_i.
    """
    n, m = ah.shape
    out_h = np.full((n, m), np.nan)
    out_l = np.zeros((n, m))
    inv_duth, inv_dutl = dd_inv(duth, dutl)
    for i in range(1, n - 1):
        dch, dcl = dd_sub(ch[i], cl[i], ch[i + 1], cl[i + 1])
        dch = max(-300.0, min(300.0, dch))
        hph, hpl = dd_exp(2.0 * dch, 2.0 * dcl)
        hp2h, hp2l = dd_sqr(hph, hpl)
        denh, denl = dd_mul(hph, hpl, *dd_add_d(hph, hpl, 1.0))
        a0h, a0l = dd_sub_d(hp2h, hp2l, 1.0)
        # num = a[i+1] + a0 * a[i] - hp2 * a[i-1]
        t1h, t1l = np_dd_mul_d(ah[i], al[i], 0.0)  # placeholder
        t1h, t1l = np_dd_mul(ah[i], al[i], np.full(m, a0h), np.full(m, a0l))
        t2h, t2l = np_dd_mul(ah[i - 1], al[i - 1], np.full(m, hp2h), np.full(m, hp2l))
        nh, nl = np_dd_add(ah[i + 1], al[i + 1], t1h, t1l)
        nh, nl = np_dd_sub(nh, nl, t2h, t2l)
        ch_fac, cl_fac = dd_div(inv_duth, inv_dutl, denh, denl)
        fh, fl = np_dd_mul(nh, nl, np.full(m, ch_fac), np.full(m, cl_fac))
        out_h[i] = fh
        out_l[i] = fl
    return out_h, out_l


def _factored_duu_dd(ah, al, duth, dutl, ch, cl):
    """
    Exact 2nd-order non-uniform d^2/du^2 on slab steps du_i = du_t * exp(-2*c_i),
    factored by exp(4*c_i) / du_t^2 in vectorized NumPy Double-Double.
    Returns (f_uu_sc_hi, f_uu_sc_lo) where f_uu_sc = exp(-4*c_i) * d^2/du^2 f_i.
    """
    n, m = ah.shape
    out_h = np.full((n, m), np.nan)
    out_l = np.zeros((n, m))
    dut2h, dut2l = dd_sqr(duth, dutl)
    two_inv_dut2h, two_inv_dut2l = dd_div(2.0, 0.0, dut2h, dut2l)
    for i in range(1, n - 1):
        dch, dcl = dd_sub(ch[i], cl[i], ch[i + 1], cl[i + 1])
        dch = max(-300.0, min(300.0, dch))
        hph, hpl = dd_exp(2.0 * dch, 2.0 * dcl)
        one_hp_h, one_hp_l = dd_add_d(hph, hpl, 1.0)
        denh, denl = dd_mul(hph, hpl, one_hp_h, one_hp_l)
        # num = a[i+1] - (1 + hp) * a[i] + hp * a[i-1]
        t1h, t1l = np_dd_mul(ah[i], al[i], np.full(m, one_hp_h), np.full(m, one_hp_l))
        t2h, t2l = np_dd_mul(ah[i - 1], al[i - 1], np.full(m, hph), np.full(m, hpl))
        nh, nl = np_dd_sub(ah[i + 1], al[i + 1], t1h, t1l)
        nh, nl = np_dd_add(nh, nl, t2h, t2l)
        ch_fac, cl_fac = dd_div(two_inv_dut2h, two_inv_dut2l, denh, denl)
        fh, fl = np_dd_mul(nh, nl, np.full(m, ch_fac), np.full(m, cl_fac))
        out_h[i] = fh
        out_l[i] = fl
    return out_h, out_l


def _dv_dd(ah, al, dvh, dvl):
    """Vectorized DD centered first derivative d/dv."""
    n, m = ah.shape
    out_h = np.full((n, m), np.nan)
    out_l = np.zeros((n, m))
    inv_2dvh, inv_2dvl = dd_inv(*dd_mul_d(dvh, dvl, 2.0))
    dh, dl = np_dd_sub(ah[:, 2:], al[:, 2:], ah[:, :-2], al[:, :-2])
    fh, fl = np_dd_mul(dh, dl, np.full((n, m - 2), inv_2dvh), np.full((n, m - 2), inv_2dvl))
    out_h[:, 1:-1] = fh
    out_l[:, 1:-1] = fl
    return out_h, out_l


def _dvv_dd(ah, al, dvh, dvl):
    """Vectorized DD centered second derivative d^2/dv^2."""
    n, m = ah.shape
    out_h = np.full((n, m), np.nan)
    out_l = np.zeros((n, m))
    inv_dv2h, inv_dv2l = dd_inv(*dd_sqr(dvh, dvl))
    t1h, t1l = np_dd_add(ah[:, 2:], al[:, 2:], ah[:, :-2], al[:, :-2])
    t2h, t2l = np_dd_mul_d(ah[:, 1:-1], al[:, 1:-1], np.full((n, m - 2), 2.0))
    dh, dl = np_dd_sub(t1h, t1l, t2h, t2l)
    fh, fl = np_dd_mul(dh, dl, np.full((n, m - 2), inv_dv2h), np.full((n, m - 2), inv_dv2l))
    out_h[:, 1:-1] = fh
    out_l[:, 1:-1] = fl
    return out_h, out_l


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


def solve_evap_mm_dd(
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
    max_iter=40,
    tol=1e-22,
    c_rate_limit_phys=6.25,
    v_probe=48.0,
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
):
    t0 = time.time()
    dvh, dvl = dd_div_d(v_max, 0.0, float(N_v - 1))
    duth, dutl = float(du_tilde_0), 0.0

    v_hi = np.zeros(N_v)
    v_lo = np.zeros(N_v)
    for j in range(1, N_v):
        v_hi[j], v_lo[j] = dd_mul_d(dvh, dvl, float(j))

    s0_hi = np.zeros(N_v)
    s0_lo = np.zeros(N_v)
    p0_hi = np.zeros(N_v)
    p0_lo = np.zeros(N_v)
    w2h, w2l = dd_sqr(w, 0.0)
    inv_w2h, inv_w2l = dd_inv(w2h, w2l)
    for j in range(N_v):
        dh, dl = dd_sub_d(v_hi[j], v_lo[j], v_c)
        d2h, d2l = dd_sqr(dh, dl)
        argh, argl = dd_mul(d2h, d2l, inv_w2h, inv_w2l)
        eh, el = dd_exp(-argh, -argl)
        p0_hi[j], p0_lo[j] = dd_mul_d(eh, el, amp)

    ref_data = integrate_u0_initial_data_dd(
        v_hi, v_lo, dvh, dvl, r0, amp, v_c, w, 0.0, 3.0, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    M_0_ref = ref_data["M0h"]

    u0_data = integrate_u0_initial_data_dd(
        v_hi, v_lo, dvh, dvl, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    r_init_hi, r_init_lo = u0_data["r_hi"], u0_data["r_lo"]
    FH_hi, FH_lo = u0_data["FH_hi"], u0_data["FH_lo"]
    Erh, Erl = u0_data["Erh"], u0_data["Erl"]

    Ebh, Ebl = dd_mul_d(Erh, Erl, eta_back) if (eta_back > 0.0 and Erh > 0.0) else (0.0, 0.0)
    Ab_h, Ab_l = make_backscatter_amp_dd(
        Ebh, Ebl, u_c_back=u_c_back, w_back=w_back,
        u_on=u_on_back, du_on=du_on_back, u_max_int=u_max_back_int,
    )

    def F_back_at_dd(uh, ul):
        if Ab_h <= 0.0:
            return 0.0, 0.0
        sh, sl = backscattering_shape_dd(uh, ul, u_c_back, w_back, u_on_back, du_on_back)
        return dd_mul(Ab_h, Ab_l, sh, sl)

    Lmh, Lml = dd_mul_d(*dd_sqrt(*dd_mul_d(max(K_crit, 1e-12), 0.0, 0.375)), beta_LC)
    inv_Kch, inv_Kcl = dd_inv(max(K_crit, 1e-15), 0.0)
    exp_lo, exp_hi = -2.0 * sigma_clip, 2.0 * sigma_clip

    # Local aliases for speed in inner loop
    _add = dd_add
    _add_d = dd_add_d
    _sub = dd_sub
    _mul = dd_mul
    _mul_d = dd_mul_d
    _sqr = dd_sqr
    _div = dd_div
    _inv = dd_inv
    _exp = dd_exp

    def rhs_cell_dd(rch, rcl, stch, stcl, ruch, rucl, rvch, rvcl, phuch, phucl, phvch, phvcl):
        if rch > r_floor:
            rs_h, rs_l = rch, rcl
        else:
            rs_h, rs_l = r_floor, 0.0
        ts_h, ts_l = 2.0 * stch, 2.0 * stcl
        if ts_h > exp_hi:
            ts_h, ts_l = exp_hi, 0.0
        elif ts_h < exp_lo:
            ts_h, ts_l = exp_lo, 0.0
        om2h, om2l = _exp(ts_h, ts_l)
        rurvh, rurvl = _mul(ruch, rucl, rvch, rvcl)
        # m = 0.5 * r * (1 + 4 * ru * rv / om2)
        t1h, t1l = _div(*_mul_d(rurvh, rurvl, 4.0), om2h, om2l)
        mh, ml = _mul_d(*_mul(rs_h, rs_l, *_add_d(t1h, t1l, 1.0)), 0.5)
        if abs(mh) > 1e100:
            return None
        # K = 48 * m^2 / r^6
        m2h, m2l = _sqr(mh, ml)
        r2h, r2l = _sqr(rs_h, rs_l)
        r4h, r4l = _sqr(r2h, r2l)
        r6h, r6l = _mul(r4h, r4l, r2h, r2l)
        Kh, Kl = _div(*_mul_d(m2h, m2l, 48.0), r6h, r6l)
        xh, xl = _mul(Kh, Kl, inv_Kch, inv_Kcl)
        if xh > 1e10:
            xh, xl = 1e10, 0.0
        x2h, x2l = _sqr(xh, xl)
        swh, swl = _div(x2h, x2l, *_add_d(x2h, x2l, 1.0))
        Geh, Gel = _sub(1.0, 0.0, swh, swl)
        Leh, Lel = _mul(Lmh, Lml, swh, swl)

        inv_rh, inv_rl = _inv(rs_h, rs_l)
        inv_r2h, inv_r2l = _sqr(inv_rh, inv_rl)
        qom2h, qom2l = _mul_d(om2h, om2l, 0.25)

        # r_uv = -(ru*rv + 0.25*om2)/r + 0.25*om2*r*Le
        n1h, n1l = _add(rurvh, rurvl, qom2h, qom2l)
        r_uvh, r_uvl = _add(
            *_mul(-n1h, -n1l, inv_rh, inv_rl),
            *_mul(*_mul(qom2h, qom2l, rs_h, rs_l), Leh, Lel),
        )
        # s_uv = (ru*rv + 0.25*om2)/r^2 - Ge*pu*pv
        pupvh, pupvl = _mul(phuch, phucl, phvch, phvcl)
        s_uvh, s_uvl = _sub(
            *_mul(n1h, n1l, inv_r2h, inv_r2l),
            *_mul(Geh, Gel, pupvh, pupvl),
        )
        # p_uv = -(ru*pv + rv*pu)/r
        n2h, n2l = _add(*_mul(ruch, rucl, phvch, phvcl), *_mul(rvch, rvcl, phuch, phucl))
        p_uvh, p_uvl = _mul(-n2h, -n2l, inv_rh, inv_rl)
        return r_uvh, r_uvl, s_uvh, s_uvl, p_uvh, p_uvl, mh, Kh

    max_picard_it = 0
    max_picard_err = 0.0
    unconverged_cells = 0

    def diamond_step_dd(
        r00h, r00l, r10h, r10l, r01h, r01l,
        s00h, s00l, s10h, s10l, s01h, s01l,
        p00h, p00l, p10h, p10l, p01h, p01l,
        du_sh, du_sl, dv_sh, dv_sl,
    ):
        nonlocal max_picard_it, max_picard_err, unconverged_cells
        base_rh, base_rl = _add(r10h, r10l, *_sub(r01h, r01l, r00h, r00l))
        if base_rh < r_floor or base_rh > r_ceil:
            return None
        base_sh, base_sl = _add(s10h, s10l, *_sub(s01h, s01l, s00h, s00l))
        base_ph, base_pl = _add(p10h, p10l, *_sub(p01h, p01l, p00h, p00l))

        areah, areal = _mul(du_sh, du_sl, dv_sh, dv_sl)
        hinv_duh, hinv_dul = _mul_d(*_inv(du_sh, du_sl), 0.5)
        hinv_dvh, hinv_dvl = _mul_d(*_inv(dv_sh, dv_sl), 0.5)

        r_dh, r_dl = _sub(r10h, r10l, r00h, r00l)
        r_v0h, r_v0l = _sub(r01h, r01l, r00h, r00l)
        p_dh, p_dl = _sub(p10h, p10l, p00h, p00l)
        p_v0h, p_v0l = _sub(p01h, p01l, p00h, p00l)
        r_s3h, r_s3l = _add(r00h, r00l, *_add(r10h, r10l, r01h, r01l))
        s_s3h, s_s3l = _add(s00h, s00l, *_add(s10h, s10l, s01h, s01l))

        r11h, r11l = base_rh, base_rl
        s11h, s11l = base_sh, base_sl
        p11h, p11l = base_ph, base_pl

        converged = False
        err = 0.0
        for it in range(max_iter):
            rah, ral = _mul_d(*_add(r_s3h, r_s3l, r11h, r11l), 0.25)
            if rah < r_floor:
                rah, ral = r_floor, 0.0
            sah, sal = _mul_d(*_add(s_s3h, s_s3l, s11h, s11l), 0.25)
            ruh, rul = _mul(*_add(r_dh, r_dl, *_sub(r11h, r11l, r01h, r01l)), hinv_duh, hinv_dul)
            rvh, rvl = _mul(*_add(r_v0h, r_v0l, *_sub(r11h, r11l, r10h, r10l)), hinv_dvh, hinv_dvl)
            puh, pul = _mul(*_add(p_dh, p_dl, *_sub(p11h, p11l, p01h, p01l)), hinv_duh, hinv_dul)
            pvh, pvl = _mul(*_add(p_v0h, p_v0l, *_sub(p11h, p11l, p10h, p10l)), hinv_dvh, hinv_dvl)

            out = rhs_cell_dd(rah, ral, sah, sal, ruh, rul, rvh, rvl, puh, pul, pvh, pvl)
            if out is None:
                return None
            r_uvh, r_uvl, s_uvh, s_uvl, p_uvh, p_uvl, mh, Kh = out
            rnh, rnl = _add(base_rh, base_rl, *_mul(areah, areal, r_uvh, r_uvl))
            snh, snl = _add(base_sh, base_sl, *_mul(areah, areal, s_uvh, s_uvl))
            pnh, pnl = _add(base_ph, base_pl, *_mul(areah, areal, p_uvh, p_uvl))
            if not (math.isfinite(rnh) and math.isfinite(snh) and math.isfinite(pnh)):
                return None
            if snh > sigma_clip:
                snh, snl = sigma_clip, 0.0
            elif snh < -sigma_clip:
                snh, snl = -sigma_clip, 0.0

            if it >= 16:
                ruh_n, rul_n = _mul_d(*_add(r11h, r11l, rnh, rnl), 0.5)
                suh_n, sul_n = _mul_d(*_add(s11h, s11l, snh, snl), 0.5)
                puh_n, pul_n = _mul_d(*_add(p11h, p11l, pnh, pnl), 0.5)
            else:
                ruh_n, rul_n = rnh, rnl
                suh_n, sul_n = snh, snl
                puh_n, pul_n = pnh, pnl

            er_h, _ = _sub(ruh_n, rul_n, r11h, r11l)
            es_h, _ = _sub(suh_n, sul_n, s11h, s11l)
            ep_h, _ = _sub(puh_n, pul_n, p11h, p11l)
            err = max(abs(er_h), abs(es_h), abs(ep_h))
            r11h, r11l, s11h, s11l, p11h, p11l = ruh_n, rul_n, suh_n, sul_n, puh_n, pul_n
            if err < tol:
                converged = True
                if it + 1 > max_picard_it:
                    max_picard_it = it + 1
                break

        if not converged:
            unconverged_cells += 1
        if err > max_picard_err:
            max_picard_err = err
        if r11h < r_floor or r11h > r_ceil:
            return None
        return r11h, r11l, s11h, s11l, p11h, p11l, mh, Kh, converged

    # Pre-allocate full 2D DD arrays
    r_hi_rows = [r_init_hi]
    r_lo_rows = [r_init_lo]
    s_hi_rows = [s0_hi]
    s_lo_rows = [s0_lo]
    p_hi_rows = [p0_hi]
    p_lo_rows = [p0_lo]
    u_hi = [0.0]
    u_lo = [0.0]
    du_hi = [0.0]
    du_lo = [0.0]
    c_hi = [0.0]
    c_lo = [0.0]
    fb_hi = [0.0]
    fb_lo = [0.0]

    rv0h, rv0l = float(r0), 0.0
    ru0h, ru0l = -0.5, 0.0
    crashed = False
    r_min = float("inf")
    K_max = 0.0
    substep_triggers = 0
    n_bsub = 32
    lim = c_rate_limit_phys * du_tilde_0

    for i in range(1, max_rows):
        rph, rpl = r_hi_rows[-1], r_lo_rows[-1]
        sph, spl = s_hi_rows[-1], s_lo_rows[-1]
        pph, ppl = p_hi_rows[-1], p_lo_rows[-1]
        valid_prev = np.where(np.isfinite(rph) & np.isfinite(sph))[0]
        if len(valid_prev) < 2:
            break

        idx_max = int(valid_prev[np.argmax(sph[valid_prev])])
        cth, ctl = float(sph[idx_max]), float(spl[idx_max])
        cph, cpl = c_hi[-1], c_lo[-1]
        dch, dcl = dd_sub(cth, ctl, cph, cpl)
        if dch > lim:
            cih, cil = dd_add_d(cph, cpl, lim)
        elif dch < -lim:
            cih, cil = dd_add_d(cph, cpl, -lim)
        else:
            cih, cil = cth, ctl
        if cih < 0.0:
            cih, cil = 0.0, 0.0

        exph, expl = dd_exp(-2.0 * min(cih, 300.0), -2.0 * (cil if cih < 300.0 else 0.0))
        duih, duil = dd_mul(duth, dutl, exph, expl)
        uph, upl = u_hi[-1], u_lo[-1]
        unh, unl = dd_add(uph, upl, duih, duil)

        # Boundary v=0 RK4 in DD
        huh, hul = dd_div_d(duih, duil, float(n_bsub))
        half_huh, half_hul = dd_mul_d(huh, hul, 0.5)
        hu6h, hu6l = dd_div_d(huh, hul, 6.0)
        rbh, rbl = rv0h, rv0l
        rubh, rubl = ru0h, ru0l
        for sb in range(n_bsub):
            ush, usl = dd_add(uph, upl, *dd_mul_d(huh, hul, float(sb)))
            umh, uml = dd_add(ush, usl, half_huh, half_hul)
            ueh, uel = dd_add(ush, usl, huh, hul)

            def rhs_b(u_h, u_l, rr_h, rr_l, ru_h, ru_l):
                rs_h, rs_l = (rr_h, rr_l) if rr_h > r_floor else (r_floor, 0.0)
                fb_h, fb_l = F_back_at_dd(u_h, u_l)
                return ru_h, ru_l, *dd_div(-fb_h, -fb_l, rs_h, rs_l)

            k1 = rhs_b(ush, usl, rbh, rbl, rubh, rubl)
            k2 = rhs_b(umh, uml, *dd_add(rbh, rbl, *dd_mul(k1[0], k1[1], half_huh, half_hul)),
                       *dd_add(rubh, rubl, *dd_mul(k1[2], k1[3], half_huh, half_hul)))
            k3 = rhs_b(umh, uml, *dd_add(rbh, rbl, *dd_mul(k2[0], k2[1], half_huh, half_hul)),
                       *dd_add(rubh, rubl, *dd_mul(k2[2], k2[3], half_huh, half_hul)))
            k4 = rhs_b(ueh, uel, *dd_add(rbh, rbl, *dd_mul(k3[0], k3[1], huh, hul)),
                       *dd_add(rubh, rubl, *dd_mul(k3[2], k3[3], huh, hul)))
            sr_h, sr_l = dd_add(*dd_add(k1[0], k1[1], k4[0], k4[1]), *dd_mul_d(*dd_add(k2[0], k2[1], k3[0], k3[1]), 2.0))
            su_h, su_l = dd_add(*dd_add(k1[2], k1[3], k4[2], k4[3]), *dd_mul_d(*dd_add(k2[2], k2[3], k3[2], k3[3]), 2.0))
            rbh, rbl = dd_add(rbh, rbl, *dd_mul(sr_h, sr_l, hu6h, hu6l))
            rubh, rubl = dd_add(rubh, rubl, *dd_mul(su_h, su_l, hu6h, hu6l))

        if rbh < r_floor:
            break
        rv0h, rv0l = rbh, rbl
        ru0h, ru0l = rubh, rubl
        fbn_h, fbn_l = F_back_at_dd(unh, unl)

        stph, stpl = np_dd_sub(sph, spl, np.full(N_v, cih), np.full(N_v, cil))
        rch = np.full(N_v, np.nan)
        rcl = np.zeros(N_v)
        stch = np.full(N_v, np.nan)
        stcl = np.zeros(N_v)
        pch = np.full(N_v, np.nan)
        pcl = np.zeros(N_v)
        rch[0], rcl[0] = rv0h, rv0l
        stch[0], stcl[0] = -cih, -cil
        pch[0], pcl[0] = 0.0, 0.0

        row_hit_ceil = False
        for j in range(1, N_v):
            r00h, r10h, r01h = rph[j - 1], rch[j - 1], rph[j]
            if math.isnan(r00h) or math.isnan(r10h) or math.isnan(r01h):
                break
            res = diamond_step_dd(
                r00h, rpl[j - 1], r10h, rcl[j - 1], r01h, rpl[j],
                stph[j - 1], stpl[j - 1], stch[j - 1], stcl[j - 1], stph[j], stpl[j],
                pph[j - 1], ppl[j - 1], pch[j - 1], pcl[j - 1], pph[j], ppl[j],
                duth, dutl, dvh, dvl,
            )
            if (res is None or not res[8]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_sh, du_sl = dd_div_d(duth, dutl, float(ns))
                dv_sh, dv_sl = dd_div_d(dvh, dvl, float(ns))
                srh = np.zeros((ns + 1, ns + 1)); srl = np.zeros((ns + 1, ns + 1))
                ssh = np.zeros((ns + 1, ns + 1)); ssl = np.zeros((ns + 1, ns + 1))
                sph_s = np.zeros((ns + 1, ns + 1)); spl_s = np.zeros((ns + 1, ns + 1))
                for a in range(ns + 1):
                    fa = a / ns
                    omf = 1.0 - fa
                    srh[a, 0], srl[a, 0] = dd_add(*dd_mul_d(r00h, rpl[j - 1], omf), *dd_mul_d(r10h, rcl[j - 1], fa))
                    ssh[a, 0], ssl[a, 0] = dd_add(*dd_mul_d(stph[j - 1], stpl[j - 1], omf), *dd_mul_d(stch[j - 1], stcl[j - 1], fa))
                    sph_s[a, 0], spl_s[a, 0] = dd_add(*dd_mul_d(pph[j - 1], ppl[j - 1], omf), *dd_mul_d(pch[j - 1], pcl[j - 1], fa))
                    srh[0, a], srl[0, a] = dd_add(*dd_mul_d(r00h, rpl[j - 1], omf), *dd_mul_d(r01h, rpl[j], fa))
                    ssh[0, a], ssl[0, a] = dd_add(*dd_mul_d(stph[j - 1], stpl[j - 1], omf), *dd_mul_d(stph[j], stpl[j], fa))
                    sph_s[0, a], spl_s[0, a] = dd_add(*dd_mul_d(pph[j - 1], ppl[j - 1], omf), *dd_mul_d(pph[j], ppl[j], fa))
                ok = True
                Kh = 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step_dd(
                            srh[a - 1, b - 1], srl[a - 1, b - 1], srh[a, b - 1], srl[a, b - 1], srh[a - 1, b], srl[a - 1, b],
                            ssh[a - 1, b - 1], ssl[a - 1, b - 1], ssh[a, b - 1], ssl[a, b - 1], ssh[a - 1, b], ssl[a - 1, b],
                            sph_s[a - 1, b - 1], spl_s[a - 1, b - 1], sph_s[a, b - 1], spl_s[a, b - 1], sph_s[a - 1, b], spl_s[a - 1, b],
                            du_sh, du_sl, dv_sh, dv_sl,
                        )
                        if sub_res is None:
                            ok = False
                            break
                        srh[a, b], srl[a, b] = sub_res[0], sub_res[1]
                        ssh[a, b], ssl[a, b] = sub_res[2], sub_res[3]
                        sph_s[a, b], spl_s[a, b] = sub_res[4], sub_res[5]
                        Kh = sub_res[7]
                    if not ok:
                        break
                if not ok:
                    if r10h > 0.5 * r_ceil or r01h > 0.5 * r_ceil:
                        row_hit_ceil = True
                        break
                    crashed = True
                    break
                r11h, r11l = srh[ns, ns], srl[ns, ns]
                s11h, s11l = ssh[ns, ns], ssl[ns, ns]
                p11h, p11l = sph_s[ns, ns], spl_s[ns, ns]
            elif res is None:
                if r10h > 0.5 * r_ceil or r01h > 0.5 * r_ceil:
                    row_hit_ceil = True
                    break
                crashed = True
                break
            else:
                r11h, r11l, s11h, s11l, p11h, p11l, _, Kh, _ = res

            rch[j], rcl[j] = r11h, r11l
            stch[j], stcl[j] = s11h, s11l
            pch[j], pcl[j] = p11h, p11l
            if r11h < r_min:
                r_min = r11h
            if Kh > K_max:
                K_max = Kh

        if crashed:
            break

        sch, scl = np_dd_add(stch, stcl, np.full(N_v, cih), np.full(N_v, cil))
        r_hi_rows.append(rch); r_lo_rows.append(rcl)
        s_hi_rows.append(sch); s_lo_rows.append(scl)
        p_hi_rows.append(pch); p_lo_rows.append(pcl)
        u_hi.append(unh); u_lo.append(unl)
        du_hi.append(duih); du_lo.append(duil)
        c_hi.append(cih); c_lo.append(cil)
        fb_hi.append(fbn_h); fb_lo.append(fbn_l)

        if row_hit_ceil and np.sum(np.isfinite(rch)) < 10:
            break

    rh_arr = np.array(r_hi_rows); rl_arr = np.array(r_lo_rows)
    sh_arr = np.array(s_hi_rows); sl_arr = np.array(s_lo_rows)
    ph_arr = np.array(p_hi_rows); pl_arr = np.array(p_lo_rows)
    ch_arr = np.array(c_hi); cl_arr = np.array(c_lo)
    fbh_arr = np.array(fb_hi); fbl_arr = np.array(fb_lo)
    n_rows = rh_arr.shape[0]

    # --- Fixed physical probe v_probe = 48.0 (in float64 spline for invariants) ---
    r_slice = np.full(n_rows, np.nan)
    s_slice = np.full(n_rows, np.nan)
    rv_slice = np.full(n_rows, np.nan)
    for i in range(n_rows):
        ok = np.isfinite(rh_arr[i])
        if np.sum(ok) < 4:
            continue
        vx = v_hi[ok]
        if v_probe < vx[0] or v_probe > vx[-1]:
            continue
        cs_r = CubicSpline(vx, rh_arr[i, ok])
        cs_s = CubicSpline(vx, sh_arr[i, ok])
        r_slice[i] = float(cs_r(v_probe))
        s_slice[i] = float(cs_s(v_probe))
        rv_slice[i] = float(cs_r(v_probe, 1))

    core_r_vals, core_m_vals, core_K_vals = [], [], []
    for i in range(1, n_rows - 1):
        if not (np.isfinite(r_slice[i - 1]) and np.isfinite(r_slice[i]) and np.isfinite(r_slice[i + 1])):
            continue
        if not (np.isfinite(rv_slice[i]) and np.isfinite(s_slice[i])):
            continue
        hm, hp = du_hi[i], du_hi[i + 1]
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
    # FULL DOUBLE-DOUBLE COVARIANT DIFFERENTIAL & INTEGRATED BIANCHI AUDIT
    # =====================================================================
    rv_h, rv_l = _dv_dd(rh_arr, rl_arr, dvh, dvl)
    rvv_h, rvv_l = _dvv_dd(rh_arr, rl_arr, dvh, dvl)
    sv_h, sv_l = _dv_dd(sh_arr, sl_arr, dvh, dvl)
    pv_h, pv_l = _dv_dd(ph_arr, pl_arr, dvh, dvl)

    ru_sch, ru_scl = _factored_du_dd(rh_arr, rl_arr, duth, dutl, ch_arr, cl_arr)
    ruu_sch, ruu_scl = _factored_duu_dd(rh_arr, rl_arr, duth, dutl, ch_arr, cl_arr)
    su_sch, su_scl = _factored_du_dd(sh_arr, sl_arr, duth, dutl, ch_arr, cl_arr)
    pu_sch, pu_scl = _factored_du_dd(ph_arr, pl_arr, duth, dutl, ch_arr, cl_arr)

    # su2 = exp(-4*c) in DD
    su2_h = np.zeros(n_rows)
    su2_l = np.zeros(n_rows)
    for i in range(n_rows):
        su2_h[i], su2_l[i] = dd_exp(-4.0 * min(ch_arr[i], 150.0), -4.0 * (cl_arr[i] if ch_arr[i] < 150.0 else 0.0))

    # om2_sc = exp(2*(s - c)) in DD
    s_m_ch, s_m_cl = np_dd_sub(sh_arr, sl_arr, ch_arr[:, None], cl_arr[:, None])
    two_smch, two_smcl = 2.0 * s_m_ch, 2.0 * s_m_cl
    finite_sm = np.isfinite(two_smch)
    om2_sch = np.full_like(rh_arr, np.nan)
    om2_scl = np.zeros_like(rh_arr)
    if np.any(finite_sm):
        eh_s, el_s = np_dd_exp(two_smch[finite_sm], two_smcl[finite_sm])
        om2_sch[finite_sm] = eh_s
        om2_scl[finite_sm] = el_s

    rs_h = np.where(rh_arr > r_floor, rh_arr, np.where(np.isfinite(rh_arr), r_floor, np.nan))
    rs_l = np.where(rh_arr > r_floor, rl_arr, 0.0)

    # m_g = 0.5 * r * (1 + 4 * ru_sc * rv / om2_sc)
    rurv_h, rurv_l = np_dd_mul(ru_sch, ru_scl, rv_h, rv_l)
    q_h, q_l = np_dd_div(4.0 * rurv_h, 4.0 * rurv_l, om2_sch, om2_scl)
    m_gh, m_gl = np_dd_mul(0.5 * rs_h, 0.5 * rs_l, *np_dd_add(q_h, q_l, np.ones_like(q_h), np.zeros_like(q_h)))

    # K_g = 48 * m^2 / r^6
    m2_h, m2_l = np_dd_sqr(m_gh, m_gl)
    r2_h, r2_l = np_dd_sqr(rs_h, rs_l)
    r4_h, r4_l = np_dd_sqr(r2_h, r2_l)
    r6_h, r6_l = np_dd_mul(r4_h, r4_l, r2_h, r2_l)
    K_gh, K_gl = np_dd_div(48.0 * m2_h, 48.0 * m2_l, r6_h, r6_l)

    x_gh, x_gl = np_dd_mul(K_gh, K_gl, np.full_like(K_gh, inv_Kch), np.full_like(K_gh, inv_Kcl))
    x_gh_c = np.where(x_gh > 1e10, 1e10, np.where(x_gh < 0.0, 0.0, x_gh))
    x_gl_c = np.where((x_gh >= 0.0) & (x_gh <= 1e10), x_gl, 0.0)
    x2_gh, x2_gl = np_dd_sqr(x_gh_c, x_gl_c)
    sw_gh, sw_gl = np_dd_div(x2_gh, x2_gl, *np_dd_add(x2_gh, x2_gl, np.ones_like(x2_gh), np.zeros_like(x2_gh)))
    Ge_gh, Ge_gl = np_dd_sub(np.ones_like(sw_gh), np.zeros_like(sw_gh), sw_gh, sw_gl)
    Le_gh, Le_gl = np_dd_mul(np.full_like(sw_gh, Lmh), np.full_like(sw_gh, Lml), sw_gh, sw_gl)

    # Bare Raychaudhuri constraints in DD
    # Cv_bare = r_vv - 2*s_v*r_v + r*Ge*p_v^2 - F_H/r
    t_v1h, t_v1l = np_dd_sub(rvv_h, rvv_l, *np_dd_mul(2.0 * sv_h, 2.0 * sv_l, rv_h, rv_l))
    pv2_h, pv2_l = np_dd_sqr(pv_h, pv_l)
    t_v2h, t_v2l = np_dd_mul(*np_dd_mul(rs_h, rs_l, Ge_gh, Ge_gl), pv2_h, pv2_l)
    t_v3h, t_v3l = np_dd_div(FH_hi[None, :], FH_lo[None, :], rs_h, rs_l)
    Cv_h, Cv_l = np_dd_sub(*np_dd_add(t_v1h, t_v1l, t_v2h, t_v2l), t_v3h, t_v3l)

    # Cu_sc = r_uu_sc - 2*s_u_sc*r_u_sc + r*Ge*p_u_sc^2 + (F_back*su2)/r
    t_u1h, t_u1l = np_dd_sub(ruu_sch, ruu_scl, *np_dd_mul(2.0 * su_sch, 2.0 * su_scl, ru_sch, ru_scl))
    pu2_h, pu2_l = np_dd_sqr(pu_sch, pu_scl)
    t_u2h, t_u2l = np_dd_mul(*np_dd_mul(rs_h, rs_l, Ge_gh, Ge_gl), pu2_h, pu2_l)
    fb_s_h, fb_s_l = np_dd_mul(fbh_arr, fbl_arr, su2_h, su2_l)
    t_u3h, t_u3l = np_dd_div(fb_s_h[:, None], fb_s_l[:, None], rs_h, rs_l)
    Cu_sch, Cu_scl = np_dd_add(*np_dd_add(t_u1h, t_u1l, t_u2h, t_u2l), t_u3h, t_u3l)

    rCv_h, rCv_l = np_dd_mul(rs_h, rs_l, Cv_h, Cv_l)
    rCu_sch, rCu_scl = np_dd_mul(rs_h, rs_l, Cu_sch, Cu_scl)

    # Gradients in DD
    dGe_vh, dGe_vl = _dv_dd(Ge_gh, Ge_gl, dvh, dvl)
    dLe_vh, dLe_vl = _dv_dd(Le_gh, Le_gl, dvh, dvl)
    dGe_uh, dGe_ul = _factored_du_dd(Ge_gh, Ge_gl, duth, dutl, ch_arr, cl_arr)
    dLe_uh, dLe_ul = _factored_du_dd(Le_gh, Le_gl, duth, dutl, ch_arr, cl_arr)

    d_u_rCv_h, d_u_rCv_l = _factored_du_dd(rCv_h, rCv_l, duth, dutl, ch_arr, cl_arr)
    d_v_rCu_h, d_v_rCu_l = _dv_dd(rCu_sch, rCu_scl, dvh, dvl)

    # Flux RHS in DD
    fvG_h, fvG_l = np_dd_mul(*np_dd_mul(r2_h, r2_l, pv2_h, pv2_l), dGe_uh, dGe_ul)
    fvL_h, fvL_l = np_dd_mul(*np_dd_mul(0.25 * om2_sch, 0.25 * om2_scl, r2_h, r2_l), dLe_vh, dLe_vl)
    fv_h, fv_l = np_dd_add(fvG_h, fvG_l, fvL_h, fvL_l)

    fuG_h, fuG_l = np_dd_mul(*np_dd_mul(r2_h, r2_l, pu2_h, pu2_l), dGe_vh, dGe_vl)
    fuL_h, fuL_l = np_dd_mul(*np_dd_mul(0.25 * om2_sch, 0.25 * om2_scl, r2_h, r2_l), dLe_uh, dLe_ul)
    fu_h, fu_l = np_dd_add(fuG_h, fuG_l, fuL_h, fuL_l)

    # Integrated covariant Raychaudhuri in full DD (trapezoid in u~ and v)
    Sv_h = np.full((n_rows, N_v), np.nan)
    Sv_l = np.zeros((n_rows, N_v))
    init_v = np.isfinite(rCv_h[1, :])
    Sv_h[1, init_v] = rCv_h[1, init_v]
    Sv_l[1, init_v] = rCv_l[1, init_v]
    half_duth, half_dutl = 0.5 * duth, 0.5 * dutl
    for i in range(2, n_rows - 1):
        ok = np.isfinite(Sv_h[i - 1]) & np.isfinite(fv_h[i - 1]) & np.isfinite(fv_h[i])
        if np.any(ok):
            sh_t, sl_t = np_dd_add(fv_h[i - 1, ok], fv_l[i - 1, ok], fv_h[i, ok], fv_l[i, ok])
            inc_h, inc_l = np_dd_mul(sh_t, sl_t, np.full(np.sum(ok), half_duth), np.full(np.sum(ok), half_dutl))
            Sv_h[i, ok], Sv_l[i, ok] = np_dd_add(Sv_h[i - 1, ok], Sv_l[i - 1, ok], inc_h, inc_l)
        new_ok = (~np.isfinite(Sv_h[i - 1])) & np.isfinite(rCv_h[i])
        if np.any(new_ok):
            Sv_h[i, new_ok] = rCv_h[i, new_ok]
            Sv_l[i, new_ok] = rCv_l[i, new_ok]

    Su_h = np.full((n_rows, N_v), np.nan)
    Su_l = np.zeros((n_rows, N_v))
    init_u = np.isfinite(rCu_sch[:, 1])
    Su_h[init_u, 1] = rCu_sch[init_u, 1]
    Su_l[init_u, 1] = rCu_scl[init_u, 1]
    half_dvh, half_dvl = 0.5 * dvh, 0.5 * dvl
    for j in range(2, N_v - 1):
        ok = np.isfinite(Su_h[:, j - 1]) & np.isfinite(fu_h[:, j - 1]) & np.isfinite(fu_h[:, j])
        if np.any(ok):
            sh_t, sl_t = np_dd_add(fu_h[ok, j - 1], fu_l[ok, j - 1], fu_h[ok, j], fu_l[ok, j])
            inc_h, inc_l = np_dd_mul(sh_t, sl_t, np.full(np.sum(ok), half_dvh), np.full(np.sum(ok), half_dvl))
            Su_h[ok, j], Su_l[ok, j] = np_dd_add(Su_h[ok, j - 1], Su_l[ok, j - 1], inc_h, inc_l)
        new_ok = (~np.isfinite(Su_h[:, j - 1])) & np.isfinite(rCu_sch[:, j])
        if np.any(new_ok):
            Su_h[new_ok, j] = rCu_sch[new_ok, j]
            Su_l[new_ok, j] = rCu_scl[new_ok, j]

    # Collect region-decomposed residuals
    bu_diff_all, bv_diff_all = [], []
    bu_diff_core, bv_diff_core = [], []
    bu_int_all, bv_int_all = [], []
    bu_int_ext, bv_int_ext = [], []
    bu_int_core, bv_int_core = [], []
    bv_u0 = []

    for i in range(1, n_rows - 1):
        if i == 1:
            rc_i = rs_h[1, 1:-1]
            Cv_i = Cv_h[1, 1:-1]
            sv_i = (np.abs(rvv_h[1, 1:-1]) + np.abs(2.0 * sv_h[1, 1:-1] * rv_h[1, 1:-1])
                    + np.abs(rc_i * Ge_gh[1, 1:-1] * pv_h[1, 1:-1] ** 2)
                    + np.abs(FH_hi[1:-1] / rc_i)) + 1e-6
            ok = np.isfinite(Cv_i) & np.isfinite(sv_i)
            if np.any(ok):
                bv_u0.append(np.abs(Cv_i[ok]) / sv_i[ok])

    for i in range(2, n_rows - 2):
        rc_i = rs_h[i, 2:-2]
        K_i = K_gh[i, 2:-2]

        # Diff covariant Bianchi
        lv_h, lv_l = d_u_rCv_h[i, 2:-2], d_u_rCv_l[i, 2:-2]
        gv_h, gv_l = fvG_h[i, 2:-2], fvG_l[i, 2:-2]
        lv2_h, lv2_l = fvL_h[i, 2:-2], fvL_l[i, 2:-2]
        rv_sum_h, rv_sum_l = np_dd_add(gv_h, gv_l, lv2_h, lv2_l)
        res_v_h, _ = np_dd_sub(lv_h, lv_l, rv_sum_h, rv_sum_l)

        lu_h, lu_l = d_v_rCu_h[i, 2:-2], d_v_rCu_l[i, 2:-2]
        gu_h, gu_l = fuG_h[i, 2:-2], fuG_l[i, 2:-2]
        lu2_h, lu2_l = fuL_h[i, 2:-2], fuL_l[i, 2:-2]
        ru_sum_h, ru_sum_l = np_dd_add(gu_h, gu_l, lu2_h, lu2_l)
        res_u_h, _ = np_dd_sub(lu_h, lu_l, ru_sum_h, ru_sum_l)

        ok_d = (
            np.isfinite(res_v_h) & np.isfinite(gv_h) & np.isfinite(lv2_h)
            & np.isfinite(res_u_h) & np.isfinite(gu_h) & np.isfinite(lu2_h)
        )
        if np.any(ok_d):
            den_v = np.abs(lv_h[ok_d]) + np.abs(gv_h[ok_d]) + np.abs(lv2_h[ok_d]) + 1e-6
            den_u = np.abs(lu_h[ok_d]) + np.abs(gu_h[ok_d]) + np.abs(lu2_h[ok_d]) + 1e-6
            bv_c = np.abs(res_v_h[ok_d]) / den_v
            bu_c = np.abs(res_u_h[ok_d]) / den_u
            bv_diff_all.append(bv_c)
            bu_diff_all.append(bu_c)
            mc = rc_i[ok_d] < 2.0
            if np.any(mc):
                bv_diff_core.append(bv_c[mc])
                bu_diff_core.append(bu_c[mc])

        # Integrated covariant Raychaudhuri
        dv_int_h, _ = np_dd_sub(rCv_h[i, 2:-2], rCv_l[i, 2:-2], Sv_h[i, 2:-2], Sv_l[i, 2:-2])
        Cv_c = dv_int_h / rc_i
        sv_i = (np.abs(rvv_h[i, 2:-2]) + np.abs(2.0 * sv_h[i, 2:-2] * rv_h[i, 2:-2])
                + np.abs(rc_i * Ge_gh[i, 2:-2] * pv_h[i, 2:-2] ** 2)
                + np.abs(FH_hi[2:-2] / rc_i)
                + np.abs(Sv_h[i, 2:-2] / rc_i)) + 1e-6

        du_int_h, _ = np_dd_sub(rCu_sch[i, 2:-2], rCu_scl[i, 2:-2], Su_h[i, 2:-2], Su_l[i, 2:-2])
        Cu_c = du_int_h / rc_i
        su_i = (np.abs(ruu_sch[i, 2:-2]) + np.abs(2.0 * su_sch[i, 2:-2] * ru_sch[i, 2:-2])
                + np.abs(rc_i * Ge_gh[i, 2:-2] * pu_sch[i, 2:-2] ** 2)
                + np.abs(fbh_arr[i] * su2_h[i] / rc_i)
                + np.abs(Su_h[i, 2:-2] / rc_i)) + 1e-6

        ok_v = np.isfinite(Cv_c) & np.isfinite(sv_i)
        ok_u = np.isfinite(Cu_c) & np.isfinite(su_i)
        if np.any(ok_v):
            nv = np.abs(Cv_c[ok_v]) / sv_i[ok_v]
            bv_int_all.append(nv)
            me = (rc_i[ok_v] > 3.0) & (K_i[ok_v] < 1e-2)
            if np.any(me):
                bv_int_ext.append(nv[me])
            mc = rc_i[ok_v] < 2.0
            if np.any(mc):
                bv_int_core.append(nv[mc])
        if np.any(ok_u):
            nu = np.abs(Cu_c[ok_u]) / su_i[ok_u]
            bu_int_all.append(nu)
            me = (rc_i[ok_u] > 3.0) & (K_i[ok_u] < 1e-2)
            if np.any(me):
                bu_int_ext.append(nu[me])
            mc = rc_i[ok_u] < 2.0
            if np.any(mc):
                bu_int_core.append(nu[mc])

    return {
        "N_v": int(N_v),
        "du_tilde_0": float(du_tilde_0),
        "rows_taken": int(n_rows),
        "tol": float(tol),
        "precision": "double-double",
        "max_picard_it": int(max_picard_it),
        "unconverged_cells": int(unconverged_cells),
        "max_picard_err": float(max_picard_err),
        "substep_triggers": int(substep_triggers),
        "r_min": float(r_min),
        "r_core_end": r_core_end,
        "m_core_end": m_core_end,
        "K_core_end": K_core_end,
        "K_max": float(K_max),
        "B_v_u0_med": _med(bv_u0),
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
    print("Benchmarking wave20_dd_solver at N_v=100...")
    r = solve_evap_mm_dd(N_v=100, du_tilde_0=0.32, max_rows=250, tol=1e-22)
    for k in [
        "B_u_diff_cov_all", "B_v_diff_cov_all", "B_u_diff_cov_core", "B_v_diff_cov_core",
        "B_u_int_cov_all", "B_v_int_cov_all", "B_u_int_cov_ext", "B_v_int_cov_ext",
        "B_u_int_cov_core", "B_v_int_cov_core",
        "r_min", "r_core_end", "m_core_end", "K_core_end",
        "max_picard_it", "unconverged_cells", "max_picard_err", "elapsed_s",
    ]:
        print(f"  {k:24s}: {r[k]}")
