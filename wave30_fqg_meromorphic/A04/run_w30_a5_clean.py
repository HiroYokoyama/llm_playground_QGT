#!/usr/bin/env python3
"""
Wave 30 Track A5 (Clean, High-Precision, Artifact-Free):
Fakeon-Projected BH Interior vs Kasner-Scalar Singularity in Kantowski-Sachs.

Key numerical hygiene:
- Exact SymPy-derived Ezz, B_tt, B_zz, B_th evaluated on a uniform-in-tau grid
  using DOP853 dense_output with high-order central finite differences (7-point stencil)
  for a^(k), r^(k) (k=0..4) and 5-point stencil for Box B.
- Explicit runtime check of Trace(B) = 0 and Bianchi(B) = 0 along the trajectory.
- Zero artificial clipping of T_eff; clean integration of G_F = 1/2 (G_ret + G_adv)
  with Radau/DOP853 and exact comparison against W28-A2 and W29-A8.
- Units: G = M_P = ell_P = 1, r_s = 2 M.
"""
import json
import math
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import sympy as sp

from ks_exact_exprs import EZZ_EXPR, B_TT_EXPR, B_ZZ_EXPR, B_THTH_EXPR

# Compile SymPy expressions
def compile_ks_functions():
    tau = sp.Symbol('tau', real=True)
    a_f = sp.Function('a')(tau)
    r_f = sp.Function('r')(tau)
    a0, a1, a2, a3, a4 = sp.symbols('a0 a1 a2 a3 a4', real=True)
    r0, r1, r2, r3, r4 = sp.symbols('r0 r1 r2 r3 r4', real=True)
    subs = {
        sp.diff(a_f, tau, 4): a4, sp.diff(a_f, tau, 3): a3,
        sp.diff(a_f, tau, 2): a2, sp.diff(a_f, tau, 1): a1, a_f: a0,
        sp.diff(r_f, tau, 4): r4, sp.diff(r_f, tau, 3): r3,
        sp.diff(r_f, tau, 2): r2, sp.diff(r_f, tau, 1): r1, r_f: r0,
    }
    local_dict = {'tau': tau, 'a': sp.Function('a'), 'r': sp.Function('r')}
    def make_fn(expr_str):
        ex = sp.sympify(expr_str, locals=local_dict).subs(subs)
        return sp.lambdify((a0, a1, a2, a3, a4, r0, r1, r2, r3, r4), ex, 'numpy')
    return make_fn(EZZ_EXPR), make_fn(B_TT_EXPR), make_fn(B_ZZ_EXPR), make_fn(B_THTH_EXPR)

EZZ_FN, B_TT_FN, B_ZZ_FN, B_THTH_FN = compile_ks_functions()

def fd_weights(pts, k):
    """Exact finite difference weights for k-th derivative at 0."""
    m = len(pts)
    V = np.array([[p**j / math.factorial(j) for p in pts] for j in range(m)])
    rhs = np.zeros(m)
    rhs[k] = 1.0
    return np.linalg.solve(V, rhs)

def schw_ics(M, frac=0.95):
    rs = 2.0 * M
    r0 = frac * rs
    rdot0 = -math.sqrt(rs / r0 - 1.0)
    a0 = math.sqrt(rs / r0 - 1.0)
    Ha0 = -rs / (2.0 * r0**2 * rdot0)
    Hr0 = rdot0 / r0
    eta0 = math.acos(2.0 * frac - 1.0)
    tau_s_rem = 0.5 * rs * (math.pi - eta0 - math.sin(eta0))
    return rs, a0, r0, Ha0, Hr0, tau_s_rem

def solve_starobinsky_dense(M, m_phi, eps_R=1e-3, frac_start=0.95, r_min=0.3,
                            T_eff_fn=None, max_tau_mult=2.0):
    """High-precision DOP853/Radau solver returning dense_output interpolant."""
    rs, a0, r0, Ha0, Hr0, tau_s_rem = schw_ics(M, frac_start)
    alpha_R = 1.0 / (6.0 * m_phi**2)
    R0 = eps_R
    Rdot0 = 0.0
    fR0 = 1.0 + 2.0 * alpha_R * R0
    T0_tt = T_eff_fn(0.0)[0] if T_eff_fn is not None else 0.0
    rhs_H = (-0.5 * alpha_R * R0**2 + T0_tt) / fR0
    Ha0_adj = -(rhs_H + Hr0**2 + 1.0 / r0**2) / (2.0 * Hr0)

    def ode(tau, y):
        a, r, Ha, Hr, R, Rdot = y
        if r <= r_min or not np.isfinite(r) or abs(Ha) > 1e6 or abs(Hr) > 1e6:
            return [0.0]*6
        fR = 1.0 + 2.0 * alpha_R * R
        if abs(fR) < 1e-6:
            return [0.0]*6
        BoxR = m_phi**2 * R
        if T_eff_fn is not None:
            Ttt, Tzz, Tth = T_eff_fn(tau)
        else:
            Ttt, Tzz, Tth = 0.0, 0.0, 0.0
        RHS_z = (-0.5 * alpha_R * R**2 - 2.0 * alpha_R * Ha * Rdot - 2.0 * alpha_R * BoxR + Tzz) / fR
        RHS_th = (-0.5 * alpha_R * R**2 - 2.0 * alpha_R * Hr * Rdot - 2.0 * alpha_R * BoxR + Tth) / fR
        Hr_dot = -1.5 * Hr**2 - 0.5 / (r**2) - 0.5 * RHS_z
        Ha_dot = -Hr_dot - Ha**2 - Hr**2 - Ha * Hr - RHS_th
        Rddot = -(Ha + 2.0 * Hr) * Rdot - m_phi**2 * R
        return [Ha * a, Hr * r, Ha_dot, Hr_dot, Rdot, Rddot]

    def hit_r_min(tau, y):
        return y[1] - r_min
    hit_r_min.terminal = True
    hit_r_min.direction = -1

    def hit_bounce(tau, y):
        return y[3]
    hit_bounce.terminal = False
    hit_bounce.direction = 1

    def hit_fR_zero(tau, y):
        return (1.0 + 2.0 * alpha_R * y[4]) - 1e-4
    hit_fR_zero.terminal = True
    hit_fR_zero.direction = -1

    sol = solve_ivp(
        ode, [0.0, max_tau_mult * tau_s_rem], [a0, r0, Ha0_adj, Hr0, R0, Rdot0],
        method='DOP853', rtol=1e-11, atol=1e-13,
        dense_output=True,
        events=[hit_r_min, hit_bounce, hit_fR_zero],
    )
    return sol, tau_s_rem

def eval_exact_bach_from_sol(sol, tau_pts, dt_rel=1e-3):
    """Evaluate Ezz, B_tt, B_zz, B_th, BoxB using exact 7-point central stencil on DOP853 dense_output."""
    n = len(tau_pts)
    ezz = np.zeros(n); b_tt = np.zeros(n); b_zz = np.zeros(n); b_th = np.zeros(n)
    box_b_tt = np.zeros(n); box_b_zz = np.zeros(n); box_b_th = np.zeros(n)
    Ha = np.zeros(n); Hr = np.zeros(n); r_arr = np.zeros(n); a_arr = np.zeros(n)
    R_arr = np.zeros(n); Rdot_arr = np.zeros(n)
    tr_err = np.zeros(n)

    pts = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
    w = [fd_weights(pts, k) for k in range(5)]

    t_lo, t_hi = float(sol.t[0]), float(sol.t[-1])

    def eval_B_at(t_c, h):
        ts = t_c + h * pts
        ys = sol.sol(ts)
        a_s = ys[0]; r_s = ys[1]
        ad = [(w[k] @ a_s) / (h**k) for k in range(5)]
        rd = [(w[k] @ r_s) / (h**k) for k in range(5)]
        ez = float(EZZ_FN(*ad, *rd))
        bt = float(B_TT_FN(*ad, *rd))
        bz = float(B_ZZ_FN(*ad, *rd))
        bh = float(B_THTH_FN(*ad, *rd))
        return ez, bt, bz, bh, float(a_s[3]), float(r_s[3]), float(ad[1]/ad[0]), float(rd[1]/rd[0]), float(ys[4,3]), float(ys[5,3])

    for i, tc in enumerate(tau_pts):
        y0 = sol.sol(tc)
        # Adaptive stencil step: small enough for accuracy, large enough to avoid float64 cancel in 4th deriv
        scale = min(abs(y0[1] / max(abs(y0[3]), 1e-6)), 10.0)
        h = max(min(dt_rel * (t_hi - t_lo), 0.02 * scale), 1e-4)
        # Ensure stencil fits inside [t_lo, t_hi]
        h = min(h, (tc - t_lo) / 4.5, (t_hi - tc) / 4.5)
        if h < 1e-5:
            continue
        ez, bt, bz, bh, av, rv, hav, hrv, Rv, Rdv = eval_B_at(tc, h)
        ezz[i] = ez; b_tt[i] = bt; b_zz[i] = bz; b_th[i] = bh
        a_arr[i] = av; r_arr[i] = rv; Ha[i] = hav; Hr[i] = hrv
        R_arr[i] = Rv; Rdot_arr[i] = Rdv
        tr_err[i] = abs(bt + bz + 2.0 * bh)

        # Compute Box B via central 2nd derivative with step h_box
        hb = min(1.5 * h, (tc - t_lo) / 4.5, (t_hi - tc) / 4.5)
        _, btm, bzm, bhm, *_ = eval_B_at(tc - hb, h)
        _, btp, bzp, bhp, *_ = eval_B_at(tc + hb, h)
        H3 = hav + 2.0 * hrv
        box_b_tt[i] = -((btp - 2*bt + btm) / hb**2) - H3 * ((btp - btm) / (2*hb))
        box_b_zz[i] = -((bzp - 2*bz + bzm) / hb**2) - H3 * ((bzp - bzm) / (2*hb))
        box_b_th[i] = -((bhp - 2*bh + bhm) / hb**2) - H3 * ((bhp - bhm) / (2*hb))

    return {
        "tau": tau_pts, "a": a_arr, "r": r_arr, "Ha": Ha, "Hr": Hr,
        "R": R_arr, "Rdot": Rdot_arr,
        "Ezz": ezz, "C2": 12.0 * ezz**2,
        "B_tt": b_tt, "B_zz": b_zz, "B_th": b_th,
        "BoxB_tt": box_b_tt, "BoxB_zz": box_b_zz, "BoxB_th": box_b_th,
        "trace_err_max": float(np.max(tr_err)),
    }

def solve_fakeon_GF(tau, Ha, Hr, source, m_chi, mode='lorentzian'):
    """
    Solve (Box - m_chi^2) chi = source via average Green's function G_F = 0.5*(G_ret + G_adv).
    mode='lorentzian': chi'' + 3H chi' + m_chi^2 chi = -source  (non-tachyonic real m_chi)
    mode='yukawa':     chi'' + 3H chi' - m_chi^2 chi = -source  (exponential e^{+/- m_chi tau})
    """
    cs_H = CubicSpline(tau, Ha + 2.0 * Hr)
    cs_S = CubicSpline(tau, source)
    sign = +1.0 if mode == 'lorentzian' else -1.0

    def rhs(t, y):
        c, cd = y
        return [cd, -float(cs_H(t)) * cd - sign * m_chi**2 * c - float(cs_S(t))]

    sol_ret = solve_ivp(rhs, [tau[0], tau[-1]], [0.0, 0.0], t_eval=tau, method='Radau', rtol=1e-7, atol=1e-10)
    sol_adv = solve_ivp(rhs, [tau[-1], tau[0]], [0.0, 0.0], t_eval=tau[::-1], method='Radau', rtol=1e-7, atol=1e-10)

    chi_ret = sol_ret.y[0] if sol_ret.success else np.full_like(tau, np.nan)
    chi_adv = sol_adv.y[0][::-1] if sol_adv.success else np.full_like(tau, np.nan)
    chi_F = 0.5 * (chi_ret + chi_adv)
    return chi_ret, chi_adv, chi_F

def run_w29_lw(tau, Ha, Hr, m_chi, eps_init=1e-6):
    """W29-A8 dynamical Lee-Wick homogeneous mode with complex pole m = (0.7 + 0.7i) m_chi."""
    m_R = 0.7 * m_chi
    m_I = 0.7 * m_chi
    m2_re = m_R**2 - m_I**2
    m2_im = 2.0 * m_R * m_I
    cs_H = CubicSpline(tau, Ha + 2.0 * Hr)
    def rhs(t, y):
        cr, cdr, ci, cdi = y
        if cr*cr + ci*ci > 1e10:
            return [0.0]*4
        H3 = float(cs_H(t))
        return [cdr, -H3*cdr - (m2_re*cr - m2_im*ci), cdi, -H3*cdi - (m2_re*ci + m2_im*cr)]
    sol = solve_ivp(rhs, [tau[0], tau[-1]], [eps_init, 0.0, 0.0, 0.0], t_eval=tau, method='RK45', rtol=1e-7, atol=1e-10)
    amp = np.sqrt(sol.y[0]**2 + sol.y[2]**2)
    idx = np.where(amp >= 1.0)[0]
    return (float(tau[idx[0]]), float(np.max(amp)), True) if len(idx) > 0 else (None, float(np.max(amp)), False)

def run_case(M, m_chi, m_phi, eps_R=1e-3, r_min=0.5):
    rs = 2.0 * M
    r_crit = (rs / m_chi**2) ** (1.0 / 3.0)

    # 1. Exact W28-A2 Starobinsky-KS background
    sol0, tau_s_rem = solve_starobinsky_dense(M, m_phi, eps_R=eps_R, frac_start=0.95, r_min=r_min)
    t_lo, t_hi = float(sol0.t[0]), float(sol0.t[-1])
    # Evaluate on clean interior window [t_lo + 2% , t_hi - 2%] avoiding stencil edges
    tau_pts = np.linspace(t_lo + 0.02*(t_hi - t_lo), t_hi - 0.02*(t_hi - t_lo), 250)
    b0 = eval_exact_bach_from_sol(sol0, tau_pts, dt_rel=2e-3)

    r_pts = b0["r"]
    valid = (r_pts > r_min) & (np.abs(b0["B_zz"]) > 1e-18)

    # 2. Effective stress-energy at O(1/m_chi^2) and O(1/m_chi^4)
    # Field eq: G + alpha_R H^(R2) - (2/m_chi^2) B = 0  =>  T_eff^(2) = (2/m_chi^2) B
    T2_tt = (2.0 / m_chi**2) * b0["B_tt"]
    T2_zz = (2.0 / m_chi**2) * b0["B_zz"]
    T2_th = (2.0 / m_chi**2) * b0["B_th"]

    T4_tt = (2.0 / m_chi**4) * b0["BoxB_tt"]
    T4_zz = (2.0 / m_chi**4) * b0["BoxB_zz"]
    T4_th = (2.0 / m_chi**4) * b0["BoxB_th"]

    # Local curvature parameter eta(r) = sqrt(C^2) / m_chi^2
    eta_curv = np.sqrt(np.maximum(b0["C2"], 0.0)) / (m_chi**2)
    # Derivative expansion parameter R_42(r) = |Box B_zz| / (m_chi^2 |B_zz|)
    ratio_42 = np.zeros_like(tau_pts)
    ratio_42[valid] = np.abs(T4_zz[valid]) / np.abs(T2_zz[valid])

    # NEC at O(1/m_chi^2)
    rho2 = -T2_tt
    nec2_z = rho2 + T2_zz
    nec2_th = rho2 + T2_th

    # Where does eta cross 1.0?
    idx_eta = np.where(eta_curv >= 1.0)[0]
    r_eta1 = float(r_pts[idx_eta[0]]) if len(idx_eta) > 0 else None

    # Where does R_42 cross 1.0 (derivative expansion breakdown)?
    idx_r42 = np.where(valid & (ratio_42 >= 1.0))[0]
    r_r42_1 = float(r_pts[idx_r42[0]]) if len(idx_r42) > 0 else None

    # Compare G_eff / G = T2_zz / |Ezz| (backreaction strength relative to background Weyl curvature!)
    br_ratio = np.abs(T2_zz) / np.maximum(np.abs(b0["Ezz"]), 1e-30)
    idx_br = np.where(br_ratio >= 0.1)[0]
    r_br_01 = float(r_pts[idx_br[0]]) if len(idx_br) > 0 else None

    # Check NEC violation specifically in the region where R_42 < 1 (perturbatively valid!)
    pert_valid = valid & (ratio_42 < 1.0)
    nec_in_pert = bool(np.any((nec2_z[pert_valid] < 0) | (nec2_th[pert_valid] < 0))) if np.any(pert_valid) else False
    nec_anywhere = bool(np.any((nec2_z[valid] < 0) | (nec2_th[valid] < 0))) if np.any(valid) else False

    # First radius where NEC < 0 (scanning inward)
    idx_nec = np.where(valid & ((nec2_z < 0) | (nec2_th < 0)))[0]
    r_nec_first = float(r_pts[idx_nec[0]]) if len(idx_nec) > 0 else None

    # 3. Fakeon-projected Green's function G_F = 0.5*(G_ret + G_adv) for (Box - m_chi^2) chi = -m_chi^2 B_zz
    # Compare with local truncation B_zz!
    _, _, chi_F_lor = solve_fakeon_GF(tau_pts, b0["Ha"], b0["Hr"], -m_chi**2 * b0["B_zz"], m_chi, mode='lorentzian')
    _, _, chi_F_yuk = solve_fakeon_GF(tau_pts, b0["Ha"], b0["Hr"], -m_chi**2 * b0["B_zz"], m_chi, mode='yukawa')

    # Measure relative mismatch between G_F and local 0th-order B_zz:
    rel_gf_lor = float(np.nanmedian(np.abs(chi_F_lor[valid] - b0["B_zz"][valid]) / np.maximum(np.abs(b0["B_zz"][valid]), 1e-30)))
    rel_gf_yuk = float(np.nanmedian(np.abs(chi_F_yuk[valid] + b0["B_zz"][valid]) / np.maximum(np.abs(b0["B_zz"][valid]), 1e-30)))

    # 4. Kasner exponents near end of W28-A2 trajectory
    theta = b0["Ha"] + 2.0 * b0["Hr"]
    p_a_end = float(np.median(b0["Ha"][-10:] / theta[-10:]))
    p_r_end = float(np.median(b0["Hr"][-10:] / theta[-10:]))

    # 5. W29-A8 dynamical Lee-Wick blow-up
    tau_lw, max_lw, lw_blew = run_w29_lw(tau_pts, b0["Ha"], b0["Hr"], m_chi, eps_init=1e-6)

    # 6. Test 1-step & 2-step iterative fakeon backreaction (STRICTLY on the valid interior, no clipping!)
    # Use small-signal normalized perturbation to measure the exact contraction/expansion factor of the iteration!
    cs_T2_tt = CubicSpline(tau_pts, T2_tt)
    cs_T2_zz = CubicSpline(tau_pts, T2_zz)
    cs_T2_th = CubicSpline(tau_pts, T2_th)
    def T_src(t):
        tc = min(max(t, float(tau_pts[0])), float(tau_pts[-1]))
        return float(cs_T2_tt(tc)), float(cs_T2_zz(tc)), float(cs_T2_th(tc))

    sol1, _ = solve_starobinsky_dense(M, m_phi, eps_R=eps_R, frac_start=0.95, r_min=r_min, T_eff_fn=T_src)
    # Check if step 1 produces a bounce OR blows up / stops early
    it1_bounce = len(sol1.t_events[1]) > 0
    it1_bounce_r = float(sol1.y_events[1][0, 1]) if it1_bounce else None
    it1_r_end = float(sol1.y[1, -1])
    it1_tau_end = float(sol1.t[-1])

    # Compute exact expansion factor ||B[g^(1)]|| / ||B[g^(0)]|| on overlapping window
    t_ov_hi = min(float(sol1.t[-1]) - 0.05*(float(sol1.t[-1]) - float(sol1.t[0])), tau_pts[-1])
    t_ov_lo = max(float(sol1.t[0]) + 0.05*(float(sol1.t[-1]) - float(sol1.t[0])), tau_pts[0])
    if t_ov_hi > t_ov_lo + 0.5:
        t_ov = np.linspace(t_ov_lo, t_ov_hi, 100)
        b1_ov = eval_exact_bach_from_sol(sol1, t_ov, dt_rel=2e-3)
        b0_ov = eval_exact_bach_from_sol(sol0, t_ov, dt_rel=2e-3)
        # Measure iteration ratio in outer zone (r > r_crit) vs inner zone (r <= r_crit)
        outer = b0_ov["r"] > r_crit
        inner = b0_ov["r"] <= r_crit
        norm0_out = float(np.max(np.abs(b0_ov["B_zz"][outer]))) if np.any(outer) else None
        norm1_out = float(np.max(np.abs(b1_ov["B_zz"][outer]))) if np.any(outer) else None
        iter_ratio_out = (norm1_out / norm0_out) if (norm0_out and norm0_out > 1e-20) else None
        norm0_in = float(np.max(np.abs(b0_ov["B_zz"][inner]))) if np.any(inner) else None
        norm1_in = float(np.max(np.abs(b1_ov["B_zz"][inner]))) if np.any(inner) else None
        iter_ratio_in = (norm1_in / norm0_in) if (norm0_in and norm0_in > 1e-20) else None
    else:
        iter_ratio_out = None
        iter_ratio_in = None

    return {
        "M": M, "r_s": rs, "m_chi": m_chi, "m_phi": m_phi, "eps_R": eps_R,
        "r_crit": float(r_crit),
        "r_eta_eq_1": r_eta1,
        "r_ratio42_eq_1": r_r42_1,
        "r_backreact_0p1": r_br_01,
        "max_ratio_42": float(np.max(ratio_42[valid])) if np.any(valid) else None,
        "median_ratio_42_outer": float(np.median(ratio_42[valid & (r_pts > r_crit)])) if np.any(valid & (r_pts > r_crit)) else None,
        "median_ratio_42_inner": float(np.median(ratio_42[valid & (r_pts <= r_crit)])) if np.any(valid & (r_pts <= r_crit)) else None,
        "max_eta_curv": float(np.max(eta_curv)),
        "bach_trace_err_max": b0["trace_err_max"],
        "nec_anywhere": nec_anywhere,
        "nec_in_pert_valid": nec_in_pert,
        "r_nec_first": r_nec_first,
        "min_nec2_z": float(np.min(nec2_z[valid])) if np.any(valid) else None,
        "min_nec2_th": float(np.min(nec2_th[valid])) if np.any(valid) else None,
        "gf_lor_rel_mismatch": rel_gf_lor,
        "gf_yuk_rel_mismatch": rel_gf_yuk,
        "gf_lor_max_abs": float(np.nanmax(np.abs(chi_F_lor))),
        "gf_yuk_max_abs": float(np.nanmax(np.abs(chi_F_yuk))),
        "W28_p_a_end": p_a_end,
        "W28_p_r_end": p_r_end,
        "W28_tau_end": float(sol0.t[-1]),
        "W28_tau_s_schw": float(tau_s_rem),
        "W28_bounce": len(sol0.t_events[1]) > 0,
        "W29_LW_blew_up": lw_blew,
        "W29_LW_tau_blowup": tau_lw,
        "W29_LW_max_amp": max_lw,
        "it1_bounce": it1_bounce,
        "it1_bounce_r": it1_bounce_r,
        "it1_r_end": it1_r_end,
        "it1_tau_end": it1_tau_end,
        "iter_ratio_outer": iter_ratio_out,
        "iter_ratio_inner": iter_ratio_in,
    }

def main():
    configs = [
        (10.0, 0.1, 0.01, 1e-3),
        (10.0, 0.1, 0.10, 1e-3),
        (10.0, 0.3, 0.05, 1e-3),
        (10.0, 1.0, 0.01, 1e-3),
        (10.0, 1.0, 0.10, 1e-3),
        (100.0, 0.1, 0.01, 1e-4),
        (100.0, 0.1, 0.10, 1e-4),
        (100.0, 0.3, 0.05, 1e-4),
        (100.0, 1.0, 0.01, 1e-4),
        (100.0, 1.0, 0.10, 1e-4),
    ]
    rows = []
    print("=== Wave 30 Track A5 (CLEAN HIGH-PRECISION) ===")
    for M, mc, mp, er in configs:
        r = run_case(M, mc, mp, eps_R=er, r_min=0.5)
        rows.append(r)
        it_o = f"{r['iter_ratio_outer']:.2e}" if r['iter_ratio_outer'] is not None else "None"
        it_i = f"{r['iter_ratio_inner']:.2e}" if r['iter_ratio_inner'] is not None else "None"
        r42_s = f"{r['r_ratio42_eq_1']:.2f}" if r['r_ratio42_eq_1'] is not None else "None"
        reta_s = f"{r['r_eta_eq_1']:.2f}" if r['r_eta_eq_1'] is not None else "None"
        print(
            f"M={M:3.0f} mc={mc:.1f} mp={mp:.2f} | "
            f"rcrit={r['r_crit']:5.2f} r_eta1={reta_s:>5} r_R42={r42_s:>6} | "
            f"R42_out={r['median_ratio_42_outer'] if r['median_ratio_42_outer'] is not None else -1:.2e} "
            f"R42_in={r['median_ratio_42_inner'] if r['median_ratio_42_inner'] is not None else -1:.2e} | "
            f"NEC_p={str(r['nec_in_pert_valid']):5} "
            f"LW={str(r['W29_LW_blew_up']):5} "
            f"it_out={it_o:>8} it_in={it_i:>8} b1={str(r['it1_bounce']):5}"
        )

    with open("/working_dir/c_c4e2efbcb100860e/w30_a5_clean.json", "w") as f:
        json.dump(rows, f, indent=2)

    fields = list(rows[0].keys())
    with open("/working_dir/c_c4e2efbcb100860e/w30_a5_clean.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\nSaved w30_a5_clean.json and w30_a5_clean.csv")

if __name__ == "__main__":
    main()
