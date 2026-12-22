#!/usr/bin/env python3
"""
Wave 34 Track A3: UV Origin, Radiative Stability & Self-Consistent Reheating
of Inverse-Power-Law Hilltop Inflation V(phi) = V_0 [1 - (M/phi)^q], q in {1, 2, 4}.

All calculations are in reduced Planck units (M_P = 1), where
M_P = 2.435e18 GeV.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, root_scalar

# Physical constants
M_P_GEV = 2.435e18
A_S_TARGET = 2.1e-9
G_STAR_REH = 106.75
C_SL = 0.5772156649015329 + math.log(2.0) - 2.0  # gamma_E + ln 2 - 2 = -0.729637...

# P-ACT-LB 1-sigma range (ACT DR6 + Planck + LB/DESI 2025)
NS_CENTER = 0.9743
NS_SIGMA = 0.0034
NS_MIN_1SIG = NS_CENTER - NS_SIGMA  # 0.9709
NS_MAX_1SIG = NS_CENTER + NS_SIGMA  # 0.9777

# For reference, also check 2-sigma
NS_MIN_2SIG = NS_CENTER - 2 * NS_SIGMA  # 0.9675
NS_MAX_2SIG = NS_CENTER + 2 * NS_SIGMA  # 0.9811


# ============================================================
# Bare potential V(phi) = V_0 [1 - (M/phi)^q]
# ============================================================

def v_ratio(phi, M, q):
    x = phi / M
    return 1.0 - x**(-q)

def dv_ratio(phi, M, q):
    x = phi / M
    return (q / M) * x**(-(q + 1))

def d2v_ratio(phi, M, q):
    x = phi / M
    return -(q * (q + 1) / M**2) * x**(-(q + 2))

def d3v_ratio(phi, M, q):
    x = phi / M
    return (q * (q + 1) * (q + 2) / M**3) * x**(-(q + 3))

def eps_v(phi, M, q):
    v = v_ratio(phi, M, q)
    if v <= 0:
        return np.inf
    vp = dv_ratio(phi, M, q)
    return 0.5 * (vp / v)**2

def eta_v(phi, M, q):
    v = v_ratio(phi, M, q)
    if v <= 0:
        return -np.inf
    vpp = d2v_ratio(phi, M, q)
    return vpp / v

def xi2_v(phi, M, q):
    v = v_ratio(phi, M, q)
    if v <= 0:
        return np.inf
    vp = dv_ratio(phi, M, q)
    vppp = d3v_ratio(phi, M, q)
    return vp * vppp / v**2

def find_phi_end_sr(M, q):
    """Solve epsilon_V(phi_end) = 1 for phi_end > M."""
    # As x -> 1+, eps_V -> inf; as x -> inf, eps_V -> 0.
    f = lambda x: eps_v(M * x, M, q) - 1.0
    x_lo = 1.0 + 1e-10
    while f(x_lo) <= 0:
        x_lo = 1.0 + (x_lo - 1.0) * 0.1
    x_hi = 2.0
    while f(x_hi) > 0:
        x_hi *= 2.0
    x_end = brentq(f, x_lo, x_hi, xtol=1e-13, rtol=1e-13)
    return M * x_end

def efolds_sr_analytic(phi, phi_end, M, q):
    """Exact analytic integral N = int_{phi_end}^{phi} (V/V') dphi."""
    x = phi / M
    xe = phi_end / M
    return (M**2 / q) * ((x**(q + 2) - xe**(q + 2)) / (q + 2) - 0.5 * (x**2 - xe**2))

def find_phi_star_sr(N_star, phi_end, M, q):
    """Invert analytic e-fold integral to find phi_* > phi_end."""
    xe = phi_end / M
    f = lambda x: efolds_sr_analytic(M * x, phi_end, M, q) - N_star
    # Estimate upper bound from large-x limit
    x_est = max(xe + 0.1, (q * (q + 2) * N_star / M**2 + xe**(q + 2))**(1.0 / (q + 2)))
    x_hi = max(x_est * 2.0, xe + 1.0)
    while f(x_hi) < 0:
        x_hi *= 2.0
    x_star = brentq(f, xe, x_hi, xtol=1e-13, rtol=1e-13)
    return M * x_star

def sr_observables(phi_star, M, q):
    """Slow-roll observables (n_s, r, alpha_s, eps_V, eta_V, xi2_V, V_0, V_*)."""
    e = eps_v(phi_star, M, q)
    et = eta_v(phi_star, M, q)
    xi2 = xi2_v(phi_star, M, q)
    ns = 1.0 - 6.0 * e + 2.0 * et
    r = 16.0 * e
    alpha_s = 16.0 * e * et - 24.0 * e**2 - 2.0 * xi2
    v_star_ratio = v_ratio(phi_star, M, q)
    V_star = 24.0 * math.pi**2 * A_S_TARGET * e
    V_0 = V_star / v_star_ratio
    return {
        "n_s": ns, "r": r, "alpha_s": alpha_s,
        "eps": e, "eta": et, "xi2": xi2,
        "V_star": V_star, "V_0": V_0, "phi_star": phi_star
    }

def rho_reh_from_T(T_GeV, g_star=G_STAR_REH):
    """Return rho_reh in M_P^4."""
    T_mp = T_GeV / M_P_GEV
    return (math.pi**2 / 30.0) * g_star * T_mp**4

def T_from_rho(rho_mp4, g_star=G_STAR_REH):
    """Return temperature in GeV from energy density in M_P^4."""
    T_mp = (30.0 * rho_mp4 / (math.pi**2 * g_star))**0.25
    return T_mp * M_P_GEV

def n_star_reheating(V_star, rho_end, T_reh_GeV, w_reh):
    """
    N_* = 61.10 + (1/4) ln(V_*^2 / rho_end) + ((1 - 3 w_reh) / (12 (1 + w_reh))) ln(rho_reh / rho_end)
    """
    rho_reh = rho_reh_from_T(T_reh_GeV)
    # Clamp rho_reh <= rho_end numerically
    ratio = min(rho_reh / rho_end, 1.0)
    term_v = 0.25 * math.log(V_star**2 / rho_end)
    term_reh = ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * math.log(ratio)
    return 61.10 + term_v + term_reh

def solve_self_consistent_sr(M, q, T_reh_GeV, w_reh):
    """
    Solve N_* = N_reh(V_*(N_*), rho_end(N_*), T_reh, w_reh) self-consistently in SR.
    In SR, rho_end = (3/2) V(phi_end) since eps_1 = 1 => (1/2) phidot^2 = (1/2) V.
    If T_reh_GeV is None, use instantaneous reheating (T_reh = T_inst, rho_reh = rho_end).
    """
    phi_end = find_phi_end_sr(M, q)
    v_end_ratio = v_ratio(phi_end, M, q)

    def residual(N):
        phi_s = find_phi_star_sr(N, phi_end, M, q)
        obs = sr_observables(phi_s, M, q)
        V_star = obs["V_star"]
        rho_end = 1.5 * obs["V_0"] * v_end_ratio
        if T_reh_GeV is None:
            N_req = 61.10 + 0.25 * math.log(V_star**2 / rho_end)
        else:
            N_req = n_star_reheating(V_star, rho_end, T_reh_GeV, w_reh)
        return N - N_req

    N_sol = brentq(residual, 20.0, 90.0, xtol=1e-11, rtol=1e-11)
    phi_s = find_phi_star_sr(N_sol, phi_end, M, q)
    obs = sr_observables(phi_s, M, q)
    rho_end = 1.5 * obs["V_0"] * v_end_ratio
    T_inst = T_from_rho(rho_end)
    obs.update({
        "N_star": N_sol,
        "phi_end": phi_end,
        "Delta_phi": phi_s - phi_end,
        "rho_end": rho_end,
        "T_inst_GeV": T_inst,
        "H_star_GeV": math.sqrt(obs["V_star"] / 3.0) * M_P_GEV,
    })
    return obs


# ============================================================
# Full Klein-Gordon Evolution & Hubble-Flow Observables
# ============================================================

def solve_kg_trajectory(M, q, phi_init, N_max=100.0):
    """
    Integrate exact KG equation in e-fold time N:
      phi' = pi_phi
      pi_phi' = -(3 - eps1)*pi_phi - (3 - eps1)*(V'/V)
    where eps1 = 0.5 * pi_phi^2.
    Start on slow-roll attractor at phi_init and integrate until eps1 = 1.
    """
    def rhs(N, y):
        phi, pi = y
        if phi <= M * (1.0 + 1e-12):
            return [0.0, 0.0]
        eps1 = 0.5 * pi**2
        v = v_ratio(phi, M, q)
        vp = dv_ratio(phi, M, q)
        dlnv = vp / v
        dpi = -(3.0 - eps1) * (pi + dlnv)
        return [pi, dpi]

    def end_event(N, y):
        phi, pi = y
        if phi <= M * (1.0 + 1e-10):
            return 0.0
        return 0.5 * pi**2 - 1.0

    end_event.terminal = True
    end_event.direction = 1

    # Start on SR attractor: pi_0 = -V'/V
    pi0 = -dv_ratio(phi_init, M, q) / v_ratio(phi_init, M, q)
    # Give a tiny buffer above phi_init for attractor relaxation
    sol = solve_ivp(
        rhs, (0.0, N_max), [phi_init, pi0],
        method="DOP853", rtol=1e-11, atol=1e-13,
        events=end_event, dense_output=True, max_step=0.2
    )
    if len(sol.t_events[0]) == 0:
        raise RuntimeError(f"KG did not reach eps1=1 for M={M}, q={q}, phi_init={phi_init}")
    N_end = sol.t_events[0][0]
    phi_end = sol.y_events[0][0][0]
    return sol, N_end, phi_end

def hubble_flow_at_N(sol, N_eval, M, q):
    """Exact Hubble-flow parameters eps1, eps2, eps3 at e-fold N_eval."""
    phi, pi = sol.sol(N_eval)
    eps1 = 0.5 * pi**2
    v = v_ratio(phi, M, q)
    vp = dv_ratio(phi, M, q)
    vpp = d2v_ratio(phi, M, q)
    dlnv = vp / v
    d2lnv = vpp / v - dlnv**2
    dpi = -(3.0 - eps1) * (pi + dlnv)
    eps2 = 2.0 * dpi / pi  # since d(ln eps1)/dN = 2 pi'/pi
    # Numerical derivative for eps3 = d ln|eps2| / dN (central diff, tiny step)
    h = 1e-5
    def get_eps2(N):
        ph, p = sol.sol(N)
        e1 = 0.5 * p**2
        dl = dv_ratio(ph, M, q) / v_ratio(ph, M, q)
        dp = -(3.0 - e1) * (p + dl)
        return 2.0 * dp / p
    eps2_p = get_eps2(N_eval + h)
    eps2_m = get_eps2(N_eval - h)
    deps2 = (eps2_p - eps2_m) / (2.0 * h)
    eps3 = deps2 / eps2 if abs(eps2) > 1e-30 else 0.0

    # Stewart-Lyth second-order observables
    ns_1 = 1.0 - 2.0 * eps1 - eps2
    ns_2 = 1.0 - 2.0 * eps1 - eps2 - 2.0 * eps1**2 - (2.0 * C_SL + 3.0) * eps1 * eps2 - C_SL * eps2 * eps3
    r_1 = 16.0 * eps1
    r_2 = 16.0 * eps1 * (1.0 + C_SL * eps2)
    alpha_s = -2.0 * eps1 * eps2 - eps2 * eps3

    # Exact A_s normalization (second-order)
    V_star = 24.0 * math.pi**2 * A_S_TARGET * eps1
    V_0 = V_star / v
    return {
        "phi_star": float(phi),
        "eps1": float(eps1), "eps2": float(eps2), "eps3": float(eps3),
        "n_s_1": float(ns_1), "n_s": float(ns_2),
        "r_1": float(r_1), "r": float(r_2),
        "alpha_s": float(alpha_s),
        "V_star": float(V_star), "V_0": float(V_0),
    }

def solve_self_consistent_kg(M, q, T_reh_GeV, w_reh):
    """Self-consistent reheating matching with full KG evolution."""
    sr = solve_self_consistent_sr(M, q, T_reh_GeV, w_reh)
    # Start 12 e-folds before SR N_* so attractor transients die completely
    N_buf = sr["N_star"] + 12.0
    phi_init = find_phi_star_sr(N_buf, sr["phi_end"], M, q)
    sol, N_end, phi_end = solve_kg_trajectory(M, q, phi_init, N_max=N_buf + 30.0)
    v_end_ratio = v_ratio(phi_end, M, q)

    def residual(N_back):
        N_eval = N_end - N_back
        obs = hubble_flow_at_N(sol, N_eval, M, q)
        V_star = obs["V_star"]
        # Exact rho_end = V(phi_end) / (1 - eps_1/3) = (3/2) V(phi_end) since eps_1 = 1
        rho_end = 1.5 * obs["V_0"] * v_end_ratio
        if T_reh_GeV is None:
            N_req = 61.10 + 0.25 * math.log(V_star**2 / rho_end)
        else:
            N_req = n_star_reheating(V_star, rho_end, T_reh_GeV, w_reh)
        return N_back - N_req

    lo = max(25.0, sr["N_star"] - 5.0)
    hi = min(N_end - 2.0, sr["N_star"] + 5.0)
    N_sol = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-10)
    obs = hubble_flow_at_N(sol, N_end - N_sol, M, q)
    rho_end = 1.5 * obs["V_0"] * v_end_ratio
    obs.update({
        "N_star": float(N_sol),
        "phi_end": float(phi_end),
        "Delta_phi": float(obs["phi_star"] - phi_end),
        "rho_end": float(rho_end),
        "T_inst_GeV": float(T_from_rho(rho_end)),
        "H_star_GeV": float(math.sqrt(obs["V_star"] / 3.0) * M_P_GEV),
        "sr_n_s": float(sr["n_s"]),
        "sr_r": float(sr["r"]),
        "sr_alpha_s": float(sr["alpha_s"]),
        "sr_N_star": float(sr["N_star"]),
        "dns_kg_minus_sr": float(obs["n_s"] - sr["n_s"]),
        "dr_rel_kg_minus_sr": float((obs["r"] - sr["r"]) / sr["r"]),
    })
    return obs


# ============================================================
# Task 2: Radiative Stability (eta-problem)
# ============================================================

def perturbed_v_and_derivs(phi, M, q, V0, c_H=0.0, dlam=0.0, c_6=0.0):
    """
    Self-consistent radiative potential:
      V(phi) = V_0 [1 - (M/phi)^q] + (1/2) c_H H^2 phi^2 + (1/4) dlam phi^4 + c_6 phi^6
    with H^2 = V(phi) / 3 =>
      V(phi) = [V_0 (1 - (M/phi)^q) + (1/4) dlam phi^4 + c_6 phi^6] / [1 - (c_H / 6) phi^2]
    Compute V, V', V'' analytically.
    """
    x = phi / M
    num = V0 * (1.0 - x**(-q)) + 0.25 * dlam * phi**4 + c_6 * phi**6
    num_p = V0 * (q / M) * x**(-(q + 1)) + dlam * phi**3 + 6.0 * c_6 * phi**5
    num_pp = -V0 * (q * (q + 1) / M**2) * x**(-(q + 2)) + 3.0 * dlam * phi**2 + 30.0 * c_6 * phi**4

    den = 1.0 - (c_H / 6.0) * phi**2
    den_p = -(c_H / 3.0) * phi
    den_pp = -(c_H / 3.0)

    if den <= 0 or num <= 0:
        return None, None, None

    V = num / den
    Vp = (num_p * den - num * den_p) / den**2
    Vpp = ((num_pp * den - num * den_pp) * den - 2.0 * (num_p * den - num * den_p) * den_p) / den**3
    return V, Vp, Vpp

def eval_perturbed_sr(M, q, N_star_ref, V0_ref, c_H=0.0, dlam=0.0, c_6=0.0):
    """
    Evaluate slow-roll observables at N_star_ref e-folds before the end of inflation
    for the perturbed potential. Returns (ok, reason, n_s, r, eps, eta, phi_star).
    """
    # Step 1: check that unperturbed phi_end region still inflates and find phi_end
    phi_end_0 = find_phi_end_sr(M, q)

    def eps_func(phi):
        V, Vp, _ = perturbed_v_and_derivs(phi, M, q, V0_ref, c_H, dlam, c_6)
        if V is None or V <= 0:
            return None
        return 0.5 * (Vp / V)**2

    def integrand(phi):
        V, Vp, _ = perturbed_v_and_derivs(phi, M, q, V0_ref, c_H, dlam, c_6)
        if V is None or Vp is None or V <= 0 or Vp <= 0:
            return np.nan
        return V / Vp

    # Integrate outward from phi_end using RK4/adaptive ODE in N = int (V/V') dphi
    # Equivalent: dphi/dN = V'/V (going backward in time from phi_end to phi_star)
    # First find phi_end where eps = 1
    e_check = eps_func(phi_end_0)
    if e_check is None:
        return False, "V_neg_at_end", np.nan, np.nan, np.nan, np.nan, np.nan

    # Search for eps = 1 near phi_end_0
    if e_check > 1.0:
        phi_hi = phi_end_0
        for _ in range(60):
            phi_hi *= 1.15
            e_h = eps_func(phi_hi)
            if e_h is None:
                return False, "V_neg_above_end", np.nan, np.nan, np.nan, np.nan, np.nan
            V, Vp, _ = perturbed_v_and_derivs(phi_hi, M, q, V0_ref, c_H, dlam, c_6)
            if Vp <= 0:
                return False, "trapped_minimum", np.nan, np.nan, np.nan, np.nan, np.nan
            if e_h < 1.0:
                break
        else:
            return False, "no_sr_region", np.nan, np.nan, np.nan, np.nan, np.nan
        phi_end = brentq(lambda p: eps_func(p) - 1.0, phi_end_0, phi_hi, xtol=1e-12)
    else:
        phi_lo = phi_end_0
        for _ in range(60):
            phi_lo = M + (phi_lo - M) * 0.5
            e_l = eps_func(phi_lo)
            if e_l is None or e_l > 1.0:
                break
        else:
            return False, "no_end", np.nan, np.nan, np.nan, np.nan, np.nan
        if eps_func(phi_lo) is None:
            return False, "V_neg_below_end", np.nan, np.nan, np.nan, np.nan, np.nan
        phi_end = brentq(lambda p: eps_func(p) - 1.0, phi_lo, phi_end_0, xtol=1e-12)

    # Integrate dphi/dN = V'/V from N=0 to N=N_star_ref
    def rhs(N, y):
        phi = y[0]
        V, Vp, _ = perturbed_v_and_derivs(phi, M, q, V0_ref, c_H, dlam, c_6)
        if V is None or V <= 0:
            return [0.0]
        return [Vp / V]

    def stop_vp_zero(N, y):
        phi = y[0]
        V, Vp, _ = perturbed_v_and_derivs(phi, M, q, V0_ref, c_H, dlam, c_6)
        if V is None or V <= 0:
            return -1.0
        return Vp

    stop_vp_zero.terminal = True
    stop_vp_zero.direction = -1

    def stop_den_zero(N, y):
        return 1.0 - (c_H / 6.0) * y[0]**2 - 1e-6

    stop_den_zero.terminal = True

    sol = solve_ivp(
        rhs, (0.0, N_star_ref), [phi_end],
        method="RK45", rtol=1e-9, atol=1e-11,
        events=[stop_vp_zero, stop_den_zero], max_step=0.5
    )
    if sol.t[-1] < N_star_ref - 1e-4 or len(sol.t_events[0]) > 0:
        return False, "hilltop_destroyed", np.nan, np.nan, np.nan, np.nan, np.nan
    if len(sol.t_events[1]) > 0:
        return False, "pole_hit", np.nan, np.nan, np.nan, np.nan, np.nan

    phi_s = sol.y[0, -1]
    V, Vp, Vpp = perturbed_v_and_derivs(phi_s, M, q, V0_ref, c_H, dlam, c_6)
    if V is None or V <= 0 or Vp <= 0:
        return False, "invalid_at_star", np.nan, np.nan, np.nan, np.nan, np.nan

    e = 0.5 * (Vp / V)**2
    et = Vpp / V
    if e >= 1.0 or abs(et) >= 1.0:
        return False, "sr_violated", np.nan, np.nan, e, et, phi_s

    ns = 1.0 - 6.0 * e + 2.0 * et
    r = 16.0 * e
    in_1sig = (NS_MIN_1SIG <= ns <= NS_MAX_1SIG)
    if not in_1sig:
        return False, "ns_out_1sig", ns, r, e, et, phi_s
    return True, "ok", ns, r, e, et, phi_s

def max_tolerable_coupling(M, q, N_star_ref, V0_ref, param_name, sign):
    """
    Binary search in log10|param| for the exact maximum tolerable coupling
    before n_s exits P-ACT-LB 1-sigma or slow-roll fails.
    """
    def check(val):
        kw = {param_name: sign * val}
        ok, reason, ns, r, e, et, phi_s = eval_perturbed_sr(M, q, N_star_ref, V0_ref, **kw)
        return ok, reason, ns

    ok0, r0, ns0 = check(0.0)
    if not ok0:
        return 0.0, f"baseline_fail:{r0}", ns0

    # Find bracket
    lo_exp = -25.0
    hi_exp = 2.0
    if param_name == "c_H":
        lo_exp, hi_exp = -8.0, 2.0
    elif param_name == "dlam":
        lo_exp, hi_exp = -25.0, -2.0
    elif param_name == "c_6":
        lo_exp, hi_exp = -25.0, 2.0

    # Ensure lo passes
    ok_lo, _, _ = check(10**lo_exp)
    if not ok_lo:
        return 0.0, "even_lo_fails", ns0
    ok_hi, _, _ = check(10**hi_exp)
    if ok_hi:
        return 10**hi_exp, "above_hi_bound", check(10**hi_exp)[2]

    for _ in range(60):
        mid = 0.5 * (lo_exp + hi_exp)
        ok_m, _, _ = check(10**mid)
        if ok_m:
            lo_exp = mid
        else:
            hi_exp = mid
    val_max = 10**lo_exp
    _, reason_fail, ns_fail = check(10**hi_exp)
    return val_max, reason_fail, ns_fail


# ============================================================
# Task 3: Graceful Exit Regularization & Swampland Bounds
# ============================================================

def reg_v_and_derivs(phi, M, q, m0):
    """V/V0 = 1 - (M / sqrt(phi^2 + m0^2))^q"""
    s2 = phi**2 + m0**2
    s = math.sqrt(s2)
    u = M / s
    uq = u**q
    v = 1.0 - uq
    vp = q * uq * phi / s2
    vpp = q * uq * (s2 - (q + 2) * phi**2) / (s2**2)
    return v, vp, vpp

def analyze_regularization(M, q, N_star_ref, m0_frac_list):
    """Check shift in phi_end, rho_end, phi_*, n_s, r due to m_0/M."""
    results = []
    for f in m0_frac_list:
        m0 = f * M
        if f >= 1.0:
            # V(0) = 0; V'(0) = 0; check if eps -> inf as phi -> 0
            # For m0 = M, V ~ (q/2)(phi/M)^2 as phi->0, so eps ~ 2/phi^2 -> inf
            pass
        def eps_f(phi):
            v, vp, _ = reg_v_and_derivs(phi, M, q, m0)
            if v <= 0:
                return np.inf
            return 0.5 * (vp / v)**2

        # Find phi_end where eps = 1 (phi_end > sqrt(max(0, M^2 - m0^2)))
        phi_zero = math.sqrt(max(0.0, M**2 - m0**2))
        phi_lo = phi_zero + max(1e-10 * M, 1e-12)
        if eps_f(phi_lo) <= 1.0:
            results.append({"m0_over_M": f, "status": "no_end"})
            continue
        phi_hi = max(M * 2.0, phi_lo * 2.0)
        while eps_f(phi_hi) > 1.0:
            phi_hi *= 2.0
        phi_end = brentq(lambda p: eps_f(p) - 1.0, phi_lo, phi_hi, xtol=1e-13)

        # Integrate N = int_{phi_end}^{phi} V/V' dphi via ODE dphi/dN = V'/V
        def rhs(N, y):
            v, vp, _ = reg_v_and_derivs(y[0], M, q, m0)
            return [vp / v]
        sol = solve_ivp(rhs, (0.0, N_star_ref), [phi_end], method="DOP853", rtol=1e-11, atol=1e-13)
        phi_s = sol.y[0, -1]
        v_s, vp_s, vpp_s = reg_v_and_derivs(phi_s, M, q, m0)
        v_e, _, _ = reg_v_and_derivs(phi_end, M, q, m0)
        e_s = 0.5 * (vp_s / v_s)**2
        et_s = vpp_s / v_s
        ns = 1.0 - 6.0 * e_s + 2.0 * et_s
        r = 16.0 * e_s
        results.append({
            "m0_over_M": f,
            "status": "ok",
            "phi_end": float(phi_end),
            "phi_star": float(phi_s),
            "v_end_over_v0": float(v_e),
            "n_s": float(ns),
            "r": float(r),
            "V_0_in_V0_unit": float(v_e),
            "phi_zero": float(phi_zero),
        })
    return results

def find_sdc_bound(q, T_reh_GeV=None, w_reh=1.0/3.0):
    """Find exact M_max and r_max such that Delta_phi = phi_* - phi_end = 1.0 M_P."""
    def f(log10M):
        M = 10**log10M
        sr = solve_self_consistent_sr(M, q, T_reh_GeV, w_reh)
        return sr["Delta_phi"] - 1.0

    # At small M, Delta_phi < 1; at large M, Delta_phi > 1
    logM_sol = brentq(f, -4.0, 1.5, xtol=1e-11)
    M_max = 10**logM_sol
    sr = solve_self_consistent_sr(M_max, q, T_reh_GeV, w_reh)
    kg = solve_self_consistent_kg(M_max, q, T_reh_GeV, w_reh)
    return {
        "q": q,
        "M_max_SDC": float(M_max),
        "Delta_phi_sr": float(sr["Delta_phi"]),
        "Delta_phi_kg": float(kg["Delta_phi"]),
        "r_max_sr": float(sr["r"]),
        "r_max_kg": float(kg["r"]),
        "n_s_sr": float(sr["n_s"]),
        "n_s_kg": float(kg["n_s"]),
        "N_star_kg": float(kg["N_star"]),
        "phi_star_kg": float(kg["phi_star"]),
        "phi_end_kg": float(kg["phi_end"]),
    }


def main():
    print("=" * 72)
    print("WAVE 34 TRACK A3: INVERSE-POWER-LAW HILLTOP STRESS TEST")
    print("=" * 72)

    # --------------------------------------------------------
    # TASK 1: Self-consistent reheating SR + full KG scan
    # --------------------------------------------------------
    q_list = [1, 2, 4]
    M_list = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    reh_cases = [
        ("inst", None, 1.0/3.0),
        ("w0_T1e10", 1e10, 0.0),
        ("w0_T1e4", 1e4, 0.0),
        ("w16_T1e4", 1e4, 1.0/6.0),
    ]

    task1_rows = []
    print("\n--- TASK 1: Self-Consistent Reheating (SR vs Full KG) ---")
    header = f"{'q':>1} {'M/M_P':>6} {'reh':>9} | {'N_*':>6} {'n_s(KG)':>8} {'n_s(SR)':>8} {'r(KG)':>10} {'alpha_s':>10} {'Dphi':>6} {'T_inst':>9} {'1sig'}"
    print(header)
    print("-" * len(header))

    for q in q_list:
        for M in M_list:
            for label, T_reh, w_reh in reh_cases:
                kg = solve_self_consistent_kg(M, q, T_reh, w_reh)
                # Ensure T_reh <= T_inst
                valid_reh = True
                if T_reh is not None and T_reh > kg["T_inst_GeV"]:
                    valid_reh = False
                in_1sig = (NS_MIN_1SIG <= kg["n_s"] <= NS_MAX_1SIG)
                in_2sig = (NS_MIN_2SIG <= kg["n_s"] <= NS_MAX_2SIG)
                row = {
                    "q": q, "M": M, "reh_case": label,
                    "T_reh_GeV": T_reh if T_reh is not None else kg["T_inst_GeV"],
                    "w_reh": w_reh, "valid_reh": valid_reh,
                    "N_star": kg["N_star"], "N_star_sr": kg["sr_N_star"],
                    "n_s_kg": kg["n_s"], "n_s_kg_1st": kg["n_s_1"], "n_s_sr": kg["sr_n_s"],
                    "dns_kg_sr": kg["dns_kg_minus_sr"],
                    "r_kg": kg["r"], "r_sr": kg["sr_r"],
                    "dr_rel": kg["dr_rel_kg_minus_sr"],
                    "alpha_s_kg": kg["alpha_s"], "alpha_s_sr": kg["sr_alpha_s"],
                    "phi_star": kg["phi_star"], "phi_end": kg["phi_end"],
                    "Delta_phi": kg["Delta_phi"],
                    "V_0": kg["V_0"], "V_star": kg["V_star"],
                    "rho_end": kg["rho_end"],
                    "T_inst_GeV": kg["T_inst_GeV"],
                    "H_star_GeV": kg["H_star_GeV"],
                    "in_PACTLB_1sig": in_1sig, "in_PACTLB_2sig": in_2sig,
                }
                task1_rows.append(row)
                print(
                    f"{q:1d} {M:6.3g} {label:>9} | {kg['N_star']:6.2f} "
                    f"{kg['n_s']:8.5f} {kg['sr_n_s']:8.5f} {kg['r']:10.3e} "
                    f"{kg['alpha_s']:10.3e} {kg['Delta_phi']:6.3f} "
                    f"{kg['T_inst_GeV']:9.2e} {'YES' if in_1sig else ('2s' if in_2sig else 'NO'):>4}"
                )

    # Fine M grid for P-ACT-LB 1-sigma coverage summary (instantaneous & T=1e4 w=0)
    print("\n--- Fine-Grid Reheating Coverage (T_reh in [1e4, T_inst], w in [0, 1/3]) ---")
    coverage = {}
    M_fine = np.logspace(-3, 1, 25)
    for q in q_list:
        hits_inst = 0
        hits_w0_1e4 = 0
        ns_inst_vals = []
        ns_w0_1e4_vals = []
        for M in M_fine:
            s_inst = solve_self_consistent_sr(float(M), q, None, 1.0/3.0)
            s_low = solve_self_consistent_sr(float(M), q, 1e4, 0.0)
            ns_inst_vals.append(s_inst["n_s"])
            ns_w0_1e4_vals.append(s_low["n_s"])
            if NS_MIN_1SIG <= s_inst["n_s"] <= NS_MAX_1SIG:
                hits_inst += 1
            if NS_MIN_1SIG <= s_low["n_s"] <= NS_MAX_1SIG:
                hits_w0_1e4 += 1
        coverage[f"q={q}"] = {
            "hits_inst_of_25": hits_inst,
            "hits_w0_1e4_of_25": hits_w0_1e4,
            "ns_inst_range": [min(ns_inst_vals), max(ns_inst_vals)],
            "ns_w0_1e4_range": [min(ns_w0_1e4_vals), max(ns_w0_1e4_vals)],
        }
        print(f"q={q}: inst hits {hits_inst}/25 (n_s in [{min(ns_inst_vals):.5f}, {max(ns_inst_vals):.5f}]); "
              f"w=0,T=1e4 hits {hits_w0_1e4}/25 (n_s in [{min(ns_w0_1e4_vals):.5f}, {max(ns_w0_1e4_vals):.5f}])")

    # --------------------------------------------------------
    # TASK 2: Radiative Stability (eta-problem)
    # --------------------------------------------------------
    print("\n--- TASK 2: Radiative Stability (max tolerable |c_H|, |dlam|, |c_6|) ---")
    task2_rows = []
    header2 = f"{'q':>1} {'M/M_P':>6} {'ns0':>7} | {'c_H+':>9} {'c_H-':>9} | {'dlam+':>9} {'dlam-':>9} | {'c_6+':>9} {'c_6-':>9}"
    print(header2)
    print("-" * len(header2))

    for q in q_list:
        for M in M_list:
            # Use instantaneous reheating baseline (largest N_*, most favorable for q=2,4)
            base = solve_self_consistent_sr(M, q, None, 1.0/3.0)
            N_ref = base["N_star"]
            V0_ref = base["V_0"]
            ns0 = base["n_s"]

            ch_p, r_chp, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "c_H", +1.0)
            ch_m, r_chm, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "c_H", -1.0)
            dl_p, r_dlp, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "dlam", +1.0)
            dl_m, r_dlm, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "dlam", -1.0)
            c6_p, r_c6p, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "c_6", +1.0)
            c6_m, r_c6m, _ = max_tolerable_coupling(M, q, N_ref, V0_ref, "c_6", -1.0)

            row2 = {
                "q": q, "M": M, "N_ref": N_ref, "V0_ref": V0_ref, "ns0": ns0,
                "phi_star_0": base["phi_star"],
                "c_H_plus_max": ch_p, "c_H_plus_fail": r_chp,
                "c_H_minus_max": ch_m, "c_H_minus_fail": r_chm,
                "dlam_plus_max": dl_p, "dlam_plus_fail": r_dlp,
                "dlam_minus_max": dl_m, "dlam_minus_fail": r_dlm,
                "c_6_plus_max": c6_p, "c_6_plus_fail": r_c6p,
                "c_6_minus_max": c6_m, "c_6_minus_fail": r_c6m,
                "c_H_min_abs": min(ch_p, ch_m),
                "dlam_min_abs": min(dl_p, dl_m),
                "c_6_min_abs": min(c6_p, c6_m),
            }
            task2_rows.append(row2)
            print(
                f"{q:1d} {M:6.3g} {ns0:7.4f} | {ch_p:9.2e} {ch_m:9.2e} | "
                f"{dl_p:9.2e} {dl_m:9.2e} | {c6_p:9.2e} {c6_m:9.2e}"
            )

    # --------------------------------------------------------
    # TASK 3: Graceful Exit Regularization & Swampland SDC Bound
    # --------------------------------------------------------
    print("\n--- TASK 3A: Swampland Distance Conjecture Bound (Delta phi < M_P) ---")
    sdc_results = []
    for q in q_list:
        for label, T_reh, w_reh in [("inst", None, 1.0/3.0), ("w0_T1e4", 1e4, 0.0)]:
            res = find_sdc_bound(q, T_reh, w_reh)
            res["reh_case"] = label
            sdc_results.append(res)
            print(
                f"q={q} ({label:>7}): M_max={res['M_max_SDC']:.5f} M_P, "
                f"r_max(KG)={res['r_max_kg']:.5e}, n_s(KG)={res['n_s_kg']:.5f}, "
                f"N_*={res['N_star_kg']:.2f}, phi_*={res['phi_star_kg']:.4f}, phi_end={res['phi_end_kg']:.4f}"
            )

    print("\n--- TASK 3B: Graceful Exit Regularization V = V0 [1 - (M/sqrt(phi^2+m0^2))^q] ---")
    m0_fracs = [0.0, 0.01, 0.1, 0.5, 0.9, 1.0]
    reg_results = {}
    for q in q_list:
        for M in [0.01, 1.0]:
            base = solve_self_consistent_sr(M, q, None, 1.0/3.0)
            rr = analyze_regularization(M, q, base["N_star"], m0_fracs)
            reg_results[f"q={q}_M={M}"] = rr
            print(f"  q={q}, M={M} (N_*={base['N_star']:.2f}):")
            for item in rr:
                if item["status"] == "ok":
                    print(f"    m0/M={item['m0_over_M']:4.2f}: phi_end={item['phi_end']:.5f}, "
                          f"v_end/V0={item['v_end_over_v0']:.5f}, n_s={item['n_s']:.5f}, r={item['r']:.3e}")
                else:
                    print(f"    m0/M={item['m0_over_M']:4.2f}: {item['status']}")

    # --------------------------------------------------------
    # Check Lyth bound inequality: Delta_phi >= sqrt(r/8) * N_*? (single-field approx)
    # --------------------------------------------------------
    print("\n--- TASK 3C: Check Refined Swampland de Sitter Conjecture (dS) ---")
    ds_checks = []
    for q in q_list:
        for M in M_list:
            base = solve_self_consistent_sr(M, q, None, 1.0/3.0)
            sqrt2eps = math.sqrt(2.0 * base["eps"])
            abs_eta = abs(base["eta"])
            ds_checks.append({
                "q": q, "M": M,
                "sqrt_2eps_at_star": sqrt2eps,
                "abs_eta_at_star": abs_eta,
            })
            print(f"q={q}, M={M:6.3g}: |V'|/V={sqrt2eps:.4e}, |V''|/V={abs_eta:.4e}")

    # --------------------------------------------------------
    # Save CSV and JSON summaries
    # --------------------------------------------------------
    with open("w34_a3_task1_reheating.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(task1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(task1_rows)

    with open("w34_a3_task2_radiative.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(task2_rows[0].keys()))
        writer.writeheader()
        writer.writerows(task2_rows)

    summary = {
        "metadata": {
            "wave": "Wave 34 Track A3",
            "date": "2026-12-22",
            "M_P_GeV": M_P_GEV,
            "A_s_target": A_S_TARGET,
            "g_star_reh": G_STAR_REH,
            "P_ACT_LB_1sigma": [NS_MIN_1SIG, NS_MAX_1SIG],
            "P_ACT_LB_2sigma": [NS_MIN_2SIG, NS_MAX_2SIG],
            "N_star_formula": "61.10 + (1/4)*ln(V_*^2/rho_end) + ((1-3w)/(12(1+w)))*ln(rho_reh/rho_end)",
        },
        "task1_summary": task1_rows,
        "task1_fine_grid_coverage": coverage,
        "task2_radiative_stability": task2_rows,
        "task3_sdc_bounds": sdc_results,
        "task3_regularization": reg_results,
        "task3_refined_dsc": ds_checks,
    }
    with open("w34_a3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved: w34_a3_task1_reheating.csv, w34_a3_task2_radiative.csv, w34_a3_summary.json")


if __name__ == "__main__":
    main()
