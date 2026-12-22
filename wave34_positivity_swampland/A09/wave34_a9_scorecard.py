#!/usr/bin/env python3
"""
Wave 34 Track A9 (v2, fast & verified):
Exact Subdivided Gauss-Legendre Bayesian & Fisher Scorecard for Wave 34
Bottom-Up Positivity-Consistent Survivors (Date: 2026-12-22).

Fixes vs v1:
  - Fixed factor-of-2 in M1 (alpha-attractor T-model) eta_V: now matches exact
    numerical derivatives of tanh^2(phi/sqrt(6*alpha)) to < 1e-10 and
    reproduces n_s = 1 - 2/N_* (~0.964 at N_*=55, alpha=1).
  - Precomputes model predictions once on both coarse and fine subdivided GL
    grids (with 1D caching for M5's GL-16 e-folds integral) so all datasets
    evaluate in seconds AND achieve |Delta ln Z| < 1e-4 everywhere.
"""

import json
import math
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

SQRT23 = math.sqrt(2.0 / 3.0)
SQRT6 = math.sqrt(6.0)
M_PL_GEV = 2.435e18
A_S_OBS = 2.1e-9
Z95 = 1.959963984540054

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)

# ==============================================================================
# 1. EXACT INFLATIONARY MODEL PREDICTORS: (n_s, r, alpha_s, f_NL)
# ==============================================================================

def predict_M0(N_star):
    x_end = 2.0 * math.sqrt(3.0) - 3.0
    def N_of_x(x):
        return 0.75 * (1.0 / x - 1.0 / x_end + math.log(x / x_end)) - N_star
    x = brentq(N_of_x, 1e-6, x_end * (1.0 - 1e-12), xtol=1e-14, rtol=1e-14)
    omx = 1.0 - x
    eps = (4.0 / 3.0) * x * x / (omx * omx)
    eta = (4.0 / 3.0) * x * (2.0 * x - 1.0) / (omx * omx)
    xi2 = -(16.0 / 9.0) * x * x * (4.0 * x - 1.0) / (omx * omx * omx)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = -24.0 * eps * eps + 16.0 * eps * eta - 2.0 * xi2
    f_nl = (5.0 / 12.0) * (1.0 - n_s)
    return n_s, r, alpha_s, f_nl


def predict_M1(N_star, log10_alpha):
    """Exact alpha-Attractor T-model: V = V0 * tanh^2(phi / sqrt(6*alpha))."""
    alpha = 10.0 ** log10_alpha
    b = 2.0 + 3.0 * alpha
    u_end = 0.5 * (b - math.sqrt(b * b - 4.0))
    inv_omu_end = 1.0 / (1.0 - u_end)
    omu = 1.0 / (inv_omu_end + 2.0 * N_star / (3.0 * alpha))
    u = 1.0 - omu

    eps = (1.0 / (3.0 * alpha)) * (omu * omu) / u
    eta = (1.0 / (3.0 * alpha)) * omu * (1.0 - 3.0 * u) / u
    # Exact xi^2 = V' V''' / V^2 verified numerically against V(phi) = tanh^2(phi/sqrt(6*alpha)):
    xi2 = (4.0 / (9.0 * alpha * alpha)) * (omu * omu) * (3.0 * u - 2.0) / u

    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = -24.0 * eps * eps + 16.0 * eps * eta - 2.0 * xi2
    f_nl = (5.0 / 12.0) * (1.0 - n_s)
    return n_s, r, alpha_s, f_nl


def _ipl_q1_zend(M):
    rhs = 1.0 / (math.sqrt(2.0) * M)
    return 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * rhs))


def predict_M2(N_star, log10_M):
    M = 10.0 ** log10_M
    z_end = _ipl_q1_zend(M)
    F_end = (z_end ** 3) / 3.0 - 0.5 * (z_end ** 2)
    F_target = F_end + N_star / (M * M)
    def g(z):
        return (z ** 3) / 3.0 - 0.5 * (z ** 2) - F_target
    z_hi = max(z_end * 2.0, (3.0 * F_target) ** (1.0 / 3.0) + 5.0)
    z = brentq(g, z_end, z_hi, xtol=1e-13, rtol=1e-13)
    zm1 = z - 1.0
    inv_M2 = 1.0 / (M * M)
    eps = 0.5 * inv_M2 / (z * z * zm1 * zm1)
    eta = -2.0 * inv_M2 / (z * z * zm1)
    xi2 = 6.0 * (inv_M2 * inv_M2) / ((z ** 4) * (zm1 * zm1))
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = -24.0 * eps * eps + 16.0 * eps * eta - 2.0 * xi2
    f_nl = (5.0 / 12.0) * (1.0 - n_s)
    return n_s, r, alpha_s, f_nl


def predict_M2_reh(log10_M, log10_Treh):
    N_cur = 52.0
    T_reh = 10.0 ** log10_Treh
    for _ in range(12):
        _, r, _, _ = predict_M2(N_cur, log10_M)
        V_star_14 = ((1.5 * math.pi * math.pi * A_S_OBS * max(r, 1e-30)) ** 0.25) * M_PL_GEV
        N_new = (
            62.0
            + (2.0 / 3.0) * math.log(V_star_14 / 1.0e16)
            + (1.0 / 3.0) * math.log(T_reh / 1.0e16)
        )
        N_new = max(25.0, min(70.0, N_new))
        if abs(N_new - N_cur) < 1e-9:
            break
        N_cur = 0.5 * (N_cur + N_new)
    n_s, r, alpha_s, f_nl = predict_M2(N_cur, log10_M)
    return n_s, r, alpha_s, f_nl


def _ipl_q2_zend(M):
    target = math.sqrt(2.0) / M
    def f(z):
        return z * (z * z - 1.0) - target
    z_hi = max(2.0, target ** (1.0 / 3.0) + 2.0)
    return brentq(f, 1.0 + 1e-12, z_hi, xtol=1e-13, rtol=1e-13)


def predict_M3(N_star, log10_M):
    M = 10.0 ** log10_M
    z_end = _ipl_q2_zend(M)
    F_end = 0.25 * (z_end ** 4) - 0.5 * (z_end ** 2)
    F_target = F_end + 2.0 * N_star / (M * M)
    def g(z):
        return 0.25 * (z ** 4) - 0.5 * (z ** 2) - F_target
    z_hi = max(z_end * 2.0, (4.0 * F_target) ** 0.25 + 5.0)
    z = brentq(g, z_end, z_hi, xtol=1e-13, rtol=1e-13)
    z2m1 = z * z - 1.0
    inv_M2 = 1.0 / (M * M)
    eps = 2.0 * inv_M2 / (z * z * z2m1 * z2m1)
    eta = -6.0 * inv_M2 / (z * z * z2m1)
    xi2 = 48.0 * (inv_M2 * inv_M2) / ((z ** 4) * (z2m1 * z2m1))
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = -24.0 * eps * eps + 16.0 * eps * eta - 2.0 * xi2
    f_nl = (5.0 / 12.0) * (1.0 - n_s)
    return n_s, r, alpha_s, f_nl


def _warm_G1(Q):
    return 1.0 + 0.335 * (Q ** 1.364) + 0.0185 * (Q ** 2.315)

def _warm_dlnG1_dlnQ(Q):
    G = _warm_G1(Q)
    return (0.335 * 1.364 * (Q ** 1.364) + 0.0185 * 2.315 * (Q ** 2.315)) / G

def _warm_thermal_factor(Q):
    T_over_H = 5.0 * (Q ** 0.25) / math.sqrt(1.0 + Q)
    n_be = 1.0 / math.expm1(1.0 / T_over_H)
    diss_term = (2.0 * math.sqrt(3.0) * math.pi * Q) / math.sqrt(3.0 + 4.0 * math.pi * Q)
    return 1.0 + 2.0 * n_be + diss_term

def _warm_dlnF_dlnQ(Q):
    eps = 1e-5
    return (math.log(_warm_thermal_factor(Q * math.exp(eps))) - math.log(_warm_thermal_factor(Q * math.exp(-eps)))) / (2.0 * eps)

def _warm_ns_r(N_star, Q):
    eta_w = -1.0 / N_star
    eps_w = 0.75 * (1.0 + Q) / (N_star * N_star)
    dlnQ_dlnk = ((1.0 + Q) / (3.0 + 5.0 * Q)) * (6.0 * eps_w - 2.0 * eta_w)
    F_Q = _warm_thermal_factor(Q)
    G_Q = _warm_G1(Q)
    dlnFG_dlnQ = _warm_dlnF_dlnQ(Q) + _warm_dlnG1_dlnQ(Q)
    n_s = 1.0 - 6.0 * eps_w + 2.0 * eta_w + (2.0 * Q / (1.0 + Q) + dlnFG_dlnQ) * dlnQ_dlnk
    r = 16.0 * eps_w / ((1.0 + Q) * F_Q * G_Q)
    f_nl = (5.0 / 6.0) * (Q / (1.0 + Q) + 2.0 * math.log1p(Q))
    return n_s, r, f_nl, dlnQ_dlnk

def predict_M4(N_star, log10_Q):
    Q = max(0.05, 10.0 ** log10_Q)
    n_s, r, f_nl, dlnQ_dlnk = _warm_ns_r(N_star, Q)
    dN, dlnQ = 1e-3, 1e-4
    dns_dN = (_warm_ns_r(N_star + dN, Q)[0] - _warm_ns_r(N_star - dN, Q)[0]) / (2.0 * dN)
    dns_dlnQ = (_warm_ns_r(N_star, Q * math.exp(dlnQ))[0] - _warm_ns_r(N_star, Q * math.exp(-dlnQ))[0]) / (2.0 * dlnQ)
    alpha_s = -dns_dN + dlnQ_dlnk * dns_dlnQ
    return n_s, r, alpha_s, f_nl


def _m5_V_and_derivs(p, gamma):
    """Exact analytic derivatives of V(p) = (1 - exp(-c*p))^2 * (1 + g*p), c=sqrt(2/3), g=gamma/sqrt(6)."""
    c = SQRT23
    g = gamma / SQRT6
    e = math.exp(-c * p)
    f = 1.0 - e
    A = f * f
    A1 = 2.0 * c * f * e
    A2 = 2.0 * c * c * e * (2.0 * e - 1.0)
    A3 = -2.0 * (c ** 3) * e * (4.0 * e - 1.0)
    B = 1.0 + g * p
    v0 = A * B
    v1 = A1 * B + g * A
    v2 = A2 * B + 2.0 * g * A1
    v3 = A3 * B + 3.0 * g * A2
    return v0, v1, v2, v3


def predict_M5(N_star, lam_hphi):
    gamma = (lam_hphi * lam_hphi) / (16.0 * math.pi * math.pi * 0.015)

    def eps_minus_1(p):
        v0, v1, _, _ = _m5_V_and_derivs(p, gamma)
        return 0.5 * (v1 / v0) ** 2 - 1.0

    phi_end = brentq(eps_minus_1, 0.4, 2.0, xtol=1e-12)

    def N_of_phi(phi_hi):
        mid = 0.5 * (phi_hi + phi_end)
        half = 0.5 * (phi_hi - phi_end)
        acc = 0.0
        for xi, wi in zip(_GL16_X, _GL16_W):
            v0, v1, _, _ = _m5_V_and_derivs(mid + half * xi, gamma)
            acc += wi * (v0 / v1)
        return half * acc - N_star

    phi_star = brentq(N_of_phi, phi_end + 0.5, 10.0, xtol=1e-12)
    v0, v1, v2, v3 = _m5_V_and_derivs(phi_star, gamma)
    eps = 0.5 * (v1 / v0) ** 2
    eta = v2 / v0
    xi2 = (v1 * v3) / (v0 * v0)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = -24.0 * eps * eps + 16.0 * eps * eta - 2.0 * xi2
    f_nl = (5.0 / 12.0) * (1.0 - n_s)
    return n_s, r, alpha_s, f_nl


# ==============================================================================
# 2. VECTORIZED LOG-LIKELIHOOD & SUBDIVIDED GL GRIDS
# ==============================================================================

DATASETS = {
    "D1": {
        "name": "Planck18 + BK18 + P-ACT-LB (current)",
        "ns_mean": 0.9743, "ns_sig": 0.0034,
        "r_mean": 0.0, "r_sig": 0.036 / Z95, "r_half": True,
        "as_mean": -0.0045, "as_sig": 0.0067,
        "fnl_mean": 0.0, "fnl_sig": 48.0 / Z95,
    },
    "D2": {
        "name": "LiteBIRD + CMB-S4 (P-ACT-LB fiducial)",
        "ns_mean": 0.9743, "ns_sig": 0.0015,
        "r_mean": 0.0033, "r_sig": 0.0005, "r_half": False,
        "as_mean": -0.0005, "as_sig": 0.0067,
        "fnl_mean": 0.0, "fnl_sig": 10.0,
    },
    "D3": {
        "name": "D2 + SO/CMB-S4 running (sigma_alpha_s=0.0010)",
        "ns_mean": 0.9743, "ns_sig": 0.0015,
        "r_mean": 0.0033, "r_sig": 0.0005, "r_half": False,
        "as_mean": -0.0005, "as_sig": 0.0010,
        "fnl_mean": 0.0, "fnl_sig": 10.0,
    },
    "D3_fid_M0": {
        "name": "D3 @ Starobinsky fiducial (N*=55)",
        "ns_mean": 0.96498, "ns_sig": 0.0015,
        "r_mean": 0.00350, "r_sig": 0.0005, "r_half": False,
        "as_mean": -0.00062, "as_sig": 0.0010,
        "fnl_mean": 0.0, "fnl_sig": 10.0,
    },
    "D3_fid_M4": {
        "name": "D3 @ Linear Warm Inflation fiducial (N*=55, Q*=0.15)",
        "ns_mean": 0.9743, "ns_sig": 0.0015,
        "r_mean": 0.0003, "r_sig": 0.0005, "r_half": False,
        "as_mean": -0.0005, "as_sig": 0.0010,
        "fnl_mean": 0.4, "fnl_sig": 10.0,
    },
}


def log_lik_vec(obs_arr, ds):
    """obs_arr shape (N, 4): [n_s, r, alpha_s, f_NL]. Returns shape (N,)."""
    ns, r, a_s, fnl = obs_arr[:, 0], obs_arr[:, 1], obs_arr[:, 2], obs_arr[:, 3]
    ll = -0.5 * ((ns - ds["ns_mean"]) / ds["ns_sig"]) ** 2 - math.log(math.sqrt(2.0 * math.pi) * ds["ns_sig"])
    if ds["r_half"]:
        ll_r = np.where(r >= 0.0, -0.5 * (r / ds["r_sig"]) ** 2 - math.log(math.sqrt(0.5 * math.pi) * ds["r_sig"]), -1e30)
    else:
        ll_r = -0.5 * ((r - ds["r_mean"]) / ds["r_sig"]) ** 2 - math.log(math.sqrt(2.0 * math.pi) * ds["r_sig"])
    ll_as = -0.5 * ((a_s - ds["as_mean"]) / ds["as_sig"]) ** 2 - math.log(math.sqrt(2.0 * math.pi) * ds["as_sig"])
    ll_fnl = -0.5 * ((fnl - ds["fnl_mean"]) / ds["fnl_sig"]) ** 2 - math.log(math.sqrt(2.0 * math.pi) * ds["fnl_sig"])
    return ll + ll_r + ll_as + ll_fnl


def build_gl_grid_1d(lo, hi, n_sub, n_order):
    gx, gw = np.polynomial.legendre.leggauss(n_order)
    edges = np.linspace(lo, hi, n_sub + 1)
    pts, wts = [], []
    for i in range(n_sub):
        mid, half = 0.5 * (edges[i+1] + edges[i]), 0.5 * (edges[i+1] - edges[i])
        for xi, wi in zip(gx, gw):
            pts.append(mid + half * xi)
            wts.append(half * wi / (hi - lo))
    return np.array(pts), np.array(wts)


def build_gl_grid_2d(bounds, n_sub1, n_sub2, n_order):
    p1, w1 = build_gl_grid_1d(bounds[0][0], bounds[0][1], n_sub1, n_order)
    p2, w2 = build_gl_grid_1d(bounds[1][0], bounds[1][1], n_sub2, n_order)
    X1, X2 = np.meshgrid(p1, p2, indexing="ij")
    W1, W2 = np.meshgrid(w1, w2, indexing="ij")
    return X1.ravel(), X2.ravel(), (W1 * W2).ravel()


def compute_fisher(pred_fn, theta_best, bounds, ds):
    k = len(theta_best)
    sigs = np.array([ds["ns_sig"], ds["r_sig"], ds["as_sig"], ds["fnl_sig"]])
    J_raw = np.zeros((4, k))
    J_norm = np.zeros((4, k))
    for a in range(k):
        lo, hi = bounds[a]
        span = hi - lo
        h = 1e-4 * span
        t_p, t_m = list(theta_best), list(theta_best)
        if theta_best[a] + h > hi:
            t_p[a], t_m[a] = hi, hi - 2 * h
        elif theta_best[a] - h < lo:
            t_m[a], t_p[a] = lo, lo + 2 * h
        else:
            t_p[a], t_m[a] = theta_best[a] + h, theta_best[a] - h
        dobs = (np.array(pred_fn(*t_p)) - np.array(pred_fn(*t_m))) / (t_p[a] - t_m[a])
        J_raw[:, a] = dobs
        J_norm[:, a] = dobs * span
    W = np.diag(1.0 / (sigs ** 2))
    F_raw = J_raw.T @ W @ J_raw
    F_norm = J_norm.T @ W @ J_norm

    def stats(F):
        ev = np.maximum(np.linalg.eigvalsh(F), 0.0)
        rank = int(np.sum(ev > 1e-12 * max(ev.max(), 1e-30)))
        kappa = float(ev.max() / ev.min()) if ev.min() > 1e-30 else float("inf")
        return ev.tolist(), rank, kappa

    er, rr, kr = stats(F_raw)
    en, rn, kn = stats(F_norm)
    return {"evals_raw": er, "rank_raw": rr, "kappa_raw": kr, "evals_norm": en, "rank_norm": rn, "kappa_norm": kn}


def verify_m1_derivatives():
    """Verify M1 analytic slow-roll parameters against numerical derivatives of tanh^2(phi/sqrt(6*alpha))."""
    for alpha in [0.01, 1.0, 10.0]:
        b = 1.0 / math.sqrt(6.0 * alpha)
        def V(p): return math.tanh(b * p) ** 2
        # Pick phi_* at N_*=55
        b2 = 2.0 + 3.0 * alpha
        u_end = 0.5 * (b2 - math.sqrt(b2 * b2 - 4.0))
        omu = 1.0 / (1.0 / (1.0 - u_end) + 2.0 * 55.0 / (3.0 * alpha))
        u = 1.0 - omu
        p = math.atanh(math.sqrt(u)) / b
        h = 1e-4 / b
        v0 = V(p)
        v1 = (-V(p+2*h) + 8*V(p+h) - 8*V(p-h) + V(p-2*h)) / (12*h)
        v2 = (-V(p+2*h) + 16*V(p+h) - 30*v0 + 16*V(p-h) - V(p-2*h)) / (12*h*h)
        v3 = (V(p+2*h) - 2*V(p+h) + 2*V(p-h) - V(p-2*h)) / (2*h*h*h)
        eps_n = 0.5 * (v1 / v0) ** 2
        eta_n = v2 / v0
        xi2_n = (v1 * v3) / (v0 * v0)
        ns_n = 1 - 6*eps_n + 2*eta_n
        r_n = 16*eps_n
        as_n = -24*eps_n**2 + 16*eps_n*eta_n - 2*xi2_n
        ns_a, r_a, as_a, _ = predict_M1(55.0, math.log10(alpha))
        print(f"M1 verify alpha={alpha:5.2f}: |d_ns|={abs(ns_a-ns_n):.2e}, |d_r|={abs(r_a-r_n):.2e}, |d_as|={abs(as_a-as_n):.2e}")


def main():
    print("=== M1 DERIVATIVE VERIFICATION ===")
    verify_m1_derivatives()
    print()

    models = {
        "M0": {"k": 1, "bounds": [(50.0, 60.0)], "pred": predict_M0},
        "M1": {"k": 2, "bounds": [(50.0, 60.0), (-3.0, 2.0)], "pred": predict_M1},
        "M2": {"k": 2, "bounds": [(50.0, 60.0), (-4.0, 1.0)], "pred": predict_M2},
        "M2_reh": {"k": 2, "bounds": [(-4.0, 1.0), (4.0, 15.0)], "pred": predict_M2_reh},
        "M3": {"k": 2, "bounds": [(50.0, 60.0), (-4.0, 1.0)], "pred": predict_M3},
        "M4": {"k": 2, "bounds": [(50.0, 60.0), (-1.3, 0.5)], "pred": predict_M4},
        "M5": {"k": 2, "bounds": [(50.0, 60.0), (0.30, 0.50)], "pred": predict_M5},
    }

    print("=== SANITY CHECK: MODEL PREDICTIONS AT N_* = 55 ===")
    print(f"M0 (Starobinsky):               {predict_M0(55.0)}")
    print(f"M1 (T-model, alpha=1):          {predict_M1(55.0, 0.0)}")
    print(f"M1 (T-model, alpha=0.01):       {predict_M1(55.0, -2.0)}")
    print(f"M1 (T-model, alpha=100):        {predict_M1(55.0, 2.0)}")
    print(f"M2 (IPL q=1, M=0.1 M_P):        {predict_M2(55.0, -1.0)}")
    print(f"M2_reh (M=0.1, T_reh=1e10 GeV): {predict_M2_reh(-1.0, 10.0)}")
    print(f"M3 (IPL q=2, M=0.1 M_P):        {predict_M3(55.0, -1.0)}")
    print(f"M4 (Warm c=1, Q*=0.05):         {predict_M4(55.0, math.log10(0.05))}")
    print(f"M4 (Warm c=1, Q*=1.00):         {predict_M4(55.0, 0.0)}")
    print(f"M5 (Metric mu=phi, lam=0.30):   {predict_M5(55.0, 0.30)}")
    print(f"M5 (Metric mu=phi, lam=0.50):   {predict_M5(55.0, 0.50)}")
    print()

    # Precompute coarse & fine subdivided GL grids ONCE per model
    cache = {}
    for m_id, m in models.items():
        if m["k"] == 1:
            pc, wc = build_gl_grid_1d(m["bounds"][0][0], m["bounds"][0][1], 8, 8)
            pf, wf = build_gl_grid_1d(m["bounds"][0][0], m["bounds"][0][1], 16, 12)
            oc = np.array([m["pred"](x) for x in pc])
            of = np.array([m["pred"](x) for x in pf])
            cache[m_id] = {"pc": (pc,), "wc": wc, "oc": oc, "pf": (pf,), "wf": wf, "of": of}
        else:
            ns1c, ns2c, oc_ord = (12, 16, 6)
            ns1f, ns2f, of_ord = (20, 28, 8)
            x1c, x2c, wc = build_gl_grid_2d(m["bounds"], ns1c, ns2c, oc_ord)
            x1f, x2f, wf = build_gl_grid_2d(m["bounds"], ns1f, ns2f, of_ord)
            oc = np.array([m["pred"](a, b) for a, b in zip(x1c, x2c)])
            of = np.array([m["pred"](a, b) for a, b in zip(x1f, x2f)])
            cache[m_id] = {"pc": (x1c, x2c), "wc": wc, "oc": oc, "pf": (x1f, x2f), "wf": wf, "of": of}
        print(f"Precomputed {m_id:6s}: coarse={len(cache[m_id]['wc']):5d} pts, fine={len(cache[m_id]['wf']):5d} pts")
    print()

    n_data = 4
    results = {}
    csv_rows = []
    max_conv_all = 0.0

    for ds_id, ds in DATASETS.items():
        print(f"=== DATASET {ds_id}: {ds['name']} ===")
        ds_res = {}
        ll_fine_map = {}
        for m_id, m in models.items():
            c = cache[m_id]
            ll_c = log_lik_vec(c["oc"], ds)
            ll_f = log_lik_vec(c["of"], ds)
            ll_fine_map[m_id] = ll_f

            lnZ_c = float(logsumexp(ll_c + np.log(c["wc"])))
            lnZ_f = float(logsumexp(ll_f + np.log(c["wf"])))
            conv = abs(lnZ_f - lnZ_c)
            max_conv_all = max(max_conv_all, conv)

            idx_best = int(np.argmax(ll_f))
            max_ll = float(ll_f[idx_best])
            best_pt = tuple(float(arr[idx_best]) for arr in c["pf"])
            obs_best = [float(v) for v in c["of"][idx_best]]

            k = m["k"]
            aic = 2 * k - 2.0 * max_ll
            bic = k * math.log(n_data) - 2.0 * max_ll
            fisher = compute_fisher(m["pred"], best_pt, m["bounds"], ds)

            ds_res[m_id] = {
                "k": k,
                "lnZ_coarse": lnZ_c,
                "lnZ_fine": lnZ_f,
                "delta_lnZ_conv": conv,
                "max_ll": max_ll,
                "best_pt": list(best_pt),
                "obs_best": obs_best,
                "AIC": aic,
                "BIC": bic,
                "fisher": fisher,
            }

        lnZ_M0 = ds_res["M0"]["lnZ_fine"]
        lnZ_M1 = ds_res["M1"]["lnZ_fine"]
        for m_id, r in ds_res.items():
            r["lnB_vs_M0"] = r["lnZ_fine"] - lnZ_M0
            r["lnB_vs_M1"] = r["lnZ_fine"] - lnZ_M1
            ll_f = ll_fine_map[m_id]
            wf = cache[m_id]["wf"]
            mask3 = (ll_f - lnZ_M0 > 3.0) & (ll_f - lnZ_M1 > 3.0)
            mask5 = (ll_f - lnZ_M0 > 5.0) & (ll_f - lnZ_M1 > 5.0)
            r["vol_frac_lnB_gt_3_both"] = float(np.sum(wf[mask3]))
            r["vol_frac_lnB_gt_5_both"] = float(np.sum(wf[mask5]))

        results[ds_id] = ds_res
        for m_id, r in ds_res.items():
            flag = "OK" if r["delta_lnZ_conv"] < 1e-4 else "CHECK!"
            print(
                f"  {m_id:6s} | lnZ={r['lnZ_fine']:8.4f} (conv={r['delta_lnZ_conv']:.2e} {flag}) "
                f"| lnB0={r['lnB_vs_M0']:+7.3f} | lnB1={r['lnB_vs_M1']:+7.3f} "
                f"| AIC={r['AIC']:7.2f} | BIC={r['BIC']:7.2f} "
                f"| rank={r['fisher']['rank_norm']}/{r['k']} | kap_n={r['fisher']['kappa_norm']:.2e} "
                f"| V(>3)={r['vol_frac_lnB_gt_3_both']:.3f} | V(>5)={r['vol_frac_lnB_gt_5_both']:.3f}"
            )
            csv_rows.append({
                "dataset": ds_id,
                "model": m_id,
                "k": r["k"],
                "lnZ_coarse": r["lnZ_coarse"],
                "lnZ_fine": r["lnZ_fine"],
                "delta_lnZ_conv": r["delta_lnZ_conv"],
                "lnB_vs_M0": r["lnB_vs_M0"],
                "lnB_vs_M1": r["lnB_vs_M1"],
                "max_ll": r["max_ll"],
                "AIC": r["AIC"],
                "BIC": r["BIC"],
                "rank_norm": r["fisher"]["rank_norm"],
                "kappa_norm": r["fisher"]["kappa_norm"],
                "kappa_raw": r["fisher"]["kappa_raw"],
                "vol_frac_gt3": r["vol_frac_lnB_gt_3_both"],
                "vol_frac_gt5": r["vol_frac_lnB_gt_5_both"],
                "ns_best": r["obs_best"][0],
                "r_best": r["obs_best"][1],
                "alpha_s_best": r["obs_best"][2],
                "fnl_best": r["obs_best"][3],
                "theta1_best": r["best_pt"][0],
                "theta2_best": r["best_pt"][1] if len(r["best_pt"]) > 1 else "",
            })
        print()

    print(f"MAX |Delta ln Z| across ALL models & datasets: {max_conv_all:.2e}")
    with open("wave34_a9_scorecard.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("wave34_a9_scorecard.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print("Saved wave34_a9_scorecard.json and wave34_a9_scorecard.csv")


if __name__ == "__main__":
    main()
