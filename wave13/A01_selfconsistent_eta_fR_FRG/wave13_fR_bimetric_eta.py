#!/usr/bin/env python3
"""
Wave 13 Agent 1: Bi-Metric & Self-Consistent Curvature-Dependent eta_h(r)
f(R) FRG Fixed-Point, Pade, RG Flow & Global Stability Analysis.

Framework (Codello-Percacci-Rahmede 2009 / Falls-Litim-Nikolov-Rahmede 2013 /
Ohta-Percacci-Vacca 2015) in standard Euclidean sign convention:
    S_E = int d^4x sqrt(g) f(R),   f(R) = (1 / 16 pi G) (2 Lambda - R) + c_2 R^2 + c_3 R^3 + ...
Dimensionless variables:
    r = R / k^2   (r > 0 on S^4, r < 0 on H^4)
    phi(r) = k^{-4} f(R) = sum_{n=0}^N g_n r^n
At the physical Reuter / FLNR NGFP:
    g_0* > 0  (lambda* = -g_0* / (2 g_1*) > 0)
    g_1* < 0  (g_N* = -1 / (16 pi g_1*) > 0)
    g_2* < 0  (so physical positive-R f_phys = -f_E has f_phys''(0) = -2 g_2 > 0!)
Wait: check sign of gamma_3:
    f_phys(R) = -f_E(R) = (M_Pl^2 / 2) [ R + R^2 / (6 M_St^2) + gamma_3 R^3 / (36 M_St^4) ]
    => g_1_phys = -g_1 > 0,  g_2_phys = -g_2 > 0,  g_3_phys = -g_3
    => Wave 12 convention:       g_3 / g_1  (sign-invariant under phi -> -phi!)
    => Starobinsky cubic ratio:  gamma_3^St = (g_1 * g_3) / g_2^2  (also sign-invariant!)

Exact Wetterich equation in d = 4 (Litim optimized cutoff, Landau-DeWitt gauge):
    d_t phi(r) + 4 phi(r) - 2 r phi'(r) = (1 / (32 pi^2)) [ T_TT(r) + T_S(r) + T_geom(r) ]
with strictly positive fluctuation denominators on the physical branch (g_1* < 0, g_2* < 0):
    D_TT(r) = (-phi'(r)) * (1 + mu_h + (beta_TT + gap_shift) * r) + (1 + delta_split) * (-phi(r))
    D_S(r)  = 3 * (-phi''(r)) * (1 + alpha_S * r)^2 + (-phi'(r)) * (1 + alpha_S * r)

Self-consistent curvature-dependent graviton anomalous dimension eta_h(r)
(NO arbitrary free parameter c_eta):
    * Model A (const):       eta_h(r) = eta_0
    * Model B (SC_kin):      eta_h(r) = eta_0 + 2 r phi''(r) / phi'(r)
                             (exact fixed-point identity d_t ln(k^2 |phi'(r)|)|_R = 0 for eta_0 = -2)
    * Model C (SC_2pt):      eta_h(r) = [ eta_0 + 2 rho(r) chi_TT(r) ] / [ 1 + chi_TT(r) / 6 ]
                             where rho(r) = r phi''(r)/phi'(r), chi_TT(r) = (-phi'(r))/D_TT(r).
    * Model D (Bi-metric):   Model C + bi-metric mass shift mu_h or split-symmetry delta_split.
"""

import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from scipy.interpolate import pade
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Physical / Cosmological Constants (Waves 10-12 anchors)
# ---------------------------------------------------------------------------
M_PL = 1.0
M_ST = 1.2391e-5               # Starobinsky scalaron mass [M_Pl]
H_INF = 6.116e-6               # Inflationary Hubble scale k_inf [M_Pl]
GAMMA3_PLANCK_2SIG = 3.075e-6  # Planck 2-sigma bound on |gamma_3|

G1_INF_PHYS = 0.5 / (H_INF**2)
G2_INF_PHYS = 1.0 / (12.0 * M_ST**2)

# ---------------------------------------------------------------------------
# Exact FLNR(2013) / CPR(2009) / OPV(2015) Heat-Kernel Coefficients in d = 4
# ---------------------------------------------------------------------------
REGULATORS = {
    "Type-I": {
        "TT":     (5.0,  -5.0/6.0,  -1.0/432.0),
        "S_phys": (1.0,   1.0/6.0,   29.0/2160.0),
        "V_gh":   (3.0,   1.0/4.0,   -7.0/1440.0),
        "beta_TT": -1.0/3.0,
        "alpha_S": -1.0/3.0,
    },
    "Type-II": {
        "TT":     (5.0,  -25.0/6.0, -5.0/432.0),
        "S_phys": (1.0,   1.0/6.0,   29.0/2160.0),
        "V_gh":   (3.0,  -1.0/2.0,   31.0/1440.0),
        "beta_TT": -1.0,
        "alpha_S": -1.0/3.0,
    },
}


def make_flow_model(N=8, reg_type="Type-I", eta_mode="const", eta_0=0.0,
                    mu_h=0.0, space="H4", delta_split=0.0):
    hk = REGULATORS[reg_type]
    b0_T, b2_T, b4_T = hk["TT"]
    b0_S, b2_S, b4_S = hk["S_phys"]
    b0_V, b2_V, b4_V = hk["V_gh"]
    beta_TT = hk["beta_TT"]
    alpha_S = hk["alpha_S"]

    gap_shift = -(1.0 / 12.0) if space == "H4" else 0.0

    r_ser = np.zeros(N + 1)
    if N >= 1:
        r_ser[1] = 1.0
    one = np.zeros(N + 1)
    one[0] = 1.0
    r2_ser = np.zeros(N + 1)
    if N >= 2:
        r2_ser[2] = 1.0

    def s_mul(a, b):
        out = np.zeros(N + 1)
        for i in range(N + 1):
            ai = a[i]
            if ai == 0.0:
                continue
            for j in range(N + 1 - i):
                out[i + j] += ai * b[j]
        return out

    def s_div(a, b):
        out = np.zeros(N + 1)
        b0 = b[0]
        if not np.isfinite(b0) or abs(b0) < 1e-24:
            return np.full(N + 1, np.nan)
        for i in range(N + 1):
            s = a[i]
            for j in range(1, i + 1):
                s -= b[j] * out[i - j]
            out[i] = s / b0
        return out

    def rhs_series(g_vec):
        # Work with physical positive-R representation inside the Wetterich trace:
        # psi(r) = -phi_E(r) so psi'(0) > 0 and psi''(0) > 0 at the physical NGFP
        phi = np.asarray(g_vec, dtype=np.float64)
        psi = -phi
        psi1 = np.zeros(N + 1)
        psi2 = np.zeros(N + 1)
        for n in range(1, N + 1):
            psi1[n - 1] = n * psi[n]
        for n in range(2, N + 1):
            psi2[n - 2] = n * (n - 1) * psi[n]

        # TT spin-2 denominator (positive on physical branch)
        D_TT = s_mul(psi1, (1.0 + mu_h) * one + (beta_TT + gap_shift) * r_ser) + (1.0 + delta_split) * psi
        chi_TT = s_div(psi1, D_TT)
        if not np.all(np.isfinite(chi_TT)):
            return np.full(N + 1, 1e12)

        # Curvature ratio rho(r) = r * psi''(r) / psi'(r) = r * phi''(r) / phi'(r)
        rho = s_mul(r_ser, s_div(psi2, psi1))
        if not np.all(np.isfinite(rho)):
            return np.full(N + 1, 1e12)

        # Self-consistent curvature-dependent graviton anomalous dimension eta_h(r)
        if eta_mode == "const":
            eta_ser = eta_0 * one
        elif eta_mode == "SC_kin":
            eta_ser = eta_0 * one + 2.0 * rho
        elif eta_mode in ("SC_2pt", "SC_2pt_bimetric"):
            num = eta_0 * one + 2.0 * s_mul(rho, chi_TT)
            den = one + (1.0 / 6.0) * chi_TT
            eta_ser = s_div(num, den)
        else:
            raise ValueError(f"Unknown eta_mode: {eta_mode}")

        if not np.all(np.isfinite(eta_ser)):
            return np.full(N + 1, 1e12)

        # TT spin-2 trace (5 dof)
        W_TT = (
            b0_T * (one - eta_ser / 6.0)
            + 2.0 * b2_T * s_mul(r_ser, one - eta_ser / 4.0)
            + 2.0 * b4_T * s_mul(r2_ser, one - eta_ser / 2.0)
        )
        T_TT = s_mul(W_TT, chi_TT)

        # Physical scalar spin-0 trace (1 dof)
        fac_S = one + alpha_S * r_ser
        fac_S2 = s_mul(fac_S, fac_S)
        D_S = 3.0 * s_mul(psi2, fac_S2) + s_mul(psi1, fac_S)
        chi_S = s_div(3.0 * psi2 + psi1, D_S)
        if not np.all(np.isfinite(chi_S)):
            return np.full(N + 1, 1e12)

        W_S = (
            b0_S * (one - eta_ser / 6.0)
            + 2.0 * b2_S * s_mul(r_ser, one - eta_ser / 4.0)
            + 2.0 * b4_S * s_mul(r2_ser, one - eta_ser / 2.0)
        )
        T_S = s_mul(W_S, chi_S)

        # Geometric vector + Faddeev-Popov ghost trace (eta_gh = 0)
        # Net dof: 3 - 2*3 - 2*1 = -5
        T_geom = (
            (-b0_V - 2.0 * b0_S) * one
            + 2.0 * (-b2_V - 2.0 * b2_S) * r_ser
            + 2.0 * (-b4_V - 2.0 * b4_S) * r2_ser
        )

        # Total Wetterich trace for Euclidean S_E = int sqrt(g) f(R)
        return (T_TT + T_S + T_geom) / (32.0 * np.pi**2)

    def beta_func(g_vec):
        rhs = rhs_series(g_vec)
        out = np.empty(N + 1)
        for n in range(N + 1):
            out[n] = (2 * n - 4) * g_vec[n] + rhs[n]
        return out

    def eval_eta(g_vec, r_vals):
        r_vals = np.asarray(r_vals, dtype=np.float64)
        poly = np.poly1d((-np.asarray(g_vec))[::-1])  # psi(r)
        p0 = poly(r_vals)
        p1 = poly.deriv(1)(r_vals)
        p2 = poly.deriv(2)(r_vals)
        D_TT = p1 * (1.0 + mu_h + (beta_TT + gap_shift) * r_vals) + (1.0 + delta_split) * p0
        chi_TT = p1 / D_TT
        rho = r_vals * p2 / p1
        if eta_mode == "const":
            return np.full_like(r_vals, eta_0)
        elif eta_mode == "SC_kin":
            return eta_0 + 2.0 * rho
        else:
            return (eta_0 + 2.0 * rho * chi_TT) / (1.0 + chi_TT / 6.0)

    return beta_func, eval_eta


def numerical_jacobian(f, x, eps=1e-7):
    n = len(x)
    J = np.zeros((n, n))
    for j in range(n):
        dx = np.zeros(n)
        step = eps * max(1.0, abs(x[j]))
        dx[j] = step
        J[:, j] = (f(x + dx) - f(x - dx)) / (2.0 * step)
    return J


def solve_fp(N=8, reg_type="Type-I", eta_mode="const", eta_0=0.0,
             mu_h=0.0, space="H4", delta_split=0.0):
    """
    Solve fixed-point polynomial equations via order continuation N=2 -> ... -> N.
    Physical Reuter/FLNR NGFP has g_0* > 0, g_1* < 0 (=> g_N* > 0, lambda* > 0).
    """
    seeds_n2 = [
        np.array([0.002, -0.015, 0.002]),
        np.array([0.003, -0.012, -0.001]),
        np.array([0.004, -0.020, -0.003]),
        np.array([0.005, -0.025, 0.005]),
        np.array([0.002, -0.008, -0.002]),
        np.array([0.001, -0.010, -0.001]),
        np.array([0.006, -0.018, -0.004]),
        np.array([0.003, -0.006, -0.001]),
    ]
    beta2, _ = make_flow_model(2, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
    g2_sol = None
    best_nrel_2 = 999
    for s in seeds_n2:
        sol = root(beta2, s, method="hybr", tol=1e-14)
        res = float(np.max(np.abs(beta2(sol.x))))
        if res < 1e-10 and sol.x[1] < 0:
            J2 = numerical_jacobian(beta2, sol.x)
            th2 = -np.linalg.eigvals(J2)
            nr2 = int(np.sum(th2.real > 0))
            if nr2 < best_nrel_2:
                best_nrel_2 = nr2
                g2_sol = sol.x.copy()
    if g2_sol is None:
        return None, 1e99, None, None, None

    g_cur = g2_sol
    best_g = g_cur
    best_res = float(np.max(np.abs(beta2(g_cur))))

    for n_cur in range(3, N + 1):
        beta_n, _ = make_flow_model(n_cur, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
        x0 = np.zeros(n_cur + 1)
        x0[:n_cur] = g_cur
        sol = root(beta_n, x0, method="hybr", tol=1e-14)
        res = float(np.max(np.abs(beta_n(sol.x))))
        if res > 1e-10:
            sol2 = root(beta_n, x0, method="lm", tol=1e-14)
            res2 = float(np.max(np.abs(beta_n(sol2.x))))
            if res2 < res:
                sol, res = sol2, res2
        if res > 1e-7 or not np.all(np.isfinite(sol.x)):
            return None, res, None, None, None
        g_cur = sol.x.copy()
        best_g = g_cur
        best_res = res

    beta_N, eval_eta = make_flow_model(N, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
    J = numerical_jacobian(beta_N, best_g)
    thetas = -np.linalg.eigvals(J)
    thetas = thetas[np.argsort(-thetas.real)]
    n_rel = int(np.sum(thetas.real > 0))
    return best_g, best_res, thetas, n_rel, eval_eta


def analyze_pade(g_vec, L=4, M=4):
    if len(g_vec) < L + M + 1:
        M = len(g_vec) - 1 - L
    p, q = pade(g_vec[:L + M + 1], M)
    roots = np.roots(q.c)
    return sorted([float(r.real) for r in roots if abs(r.imag) < 1e-6])


def integrate_to_inflation(g_star, N, reg_type, eta_mode, eta_0, mu_h, space, delta_split):
    beta_fn, _ = make_flow_model(N, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
    g1_star = g_star[1]  # negative
    g1_abs = abs(g1_star)
    t_inf = -0.5 * np.log(G1_INF_PHYS / max(g1_abs, 1e-8))

    # Perturb along relevant g_1 direction toward larger |g_1| in IR
    y0 = g_star.copy()
    y0[1] *= (1.0 + 1e-3)

    def rhs_ode(t, y):
        v = beta_fn(y)
        if not np.all(np.isfinite(v)):
            return np.zeros_like(y)
        m = np.max(np.abs(v))
        if m > 1e12:
            v = v * (1e12 / m)
        return v

    sol = solve_ivp(rhs_ode, (0.0, -4.0), y0, method="RK45",
                    rtol=1e-6, atol=1e-9, max_step=0.1)
    g_mid = sol.y[:, -1]
    t_mid = sol.t[-1]

    # Canonical scaling from t_mid to t_inf:
    # g_1 ~ k^-2, g_2 ~ const, g_3 ~ k^+2
    dt_rem = t_inf - t_mid
    g1_inf = g_mid[1] * np.exp(-2.0 * dt_rem)
    g2_inf = g_mid[2]
    g3_inf = g_mid[3] * np.exp(+2.0 * dt_rem)

    g3_g1_uv = g_star[3] / g_star[1]
    gamma3_st_uv = (g_star[1] * g_star[3]) / (g_star[2]**2) if abs(g_star[2]) > 1e-16 else np.nan
    g3_g1_inf = g3_inf / g1_inf
    gamma3_st_inf = (g1_inf * g3_inf) / (g2_inf**2) if abs(g2_inf) > 1e-16 else np.nan

    # Global stability on R in [0, 300 M_St^2] => x = R/(6 M_St^2) in [0, 50]
    x = np.linspace(0.0, 50.0, 501)
    fp_x = 1.0 + 2.0 * x + 3.0 * gamma3_st_inf * (x**2)
    fpp_x = 2.0 + 6.0 * gamma3_st_inf * x
    min_fp = float(np.min(fp_x))
    min_fpp = float(np.min(fpp_x))
    r_crit_m2 = (-2.0 / gamma3_st_inf) if (gamma3_st_inf < 0) else np.inf

    return {
        "t_inf": t_inf,
        "g3_g1_uv": g3_g1_uv,
        "gamma3_st_uv": gamma3_st_uv,
        "g3_g1_inf": g3_g1_inf,
        "gamma3_st_inf": gamma3_st_inf,
        "tension_st": abs(gamma3_st_inf) / GAMMA3_PLANCK_2SIG,
        "tension_g3g1": abs(g3_g1_inf) / GAMMA3_PLANCK_2SIG,
        "min_fp": min_fp,
        "min_fpp": min_fpp,
        "ghost_free": (min_fpp > 0.0),
        "stable_fp": (min_fp > 0.0),
        "r_crit_m2": r_crit_m2,
        "ode_ok": bool(sol.success),
    }


def main():
    print("=" * 100)
    print("WAVE 13 AGENT 1: BI-METRIC & SELF-CONSISTENT CURVATURE-DEPENDENT eta_h(r) f(R) FRG")
    print("=" * 100)
    print(f"Anchors: M_St = {M_ST:.4e} M_Pl | H_inf = {H_INF:.4e} M_Pl | Planck 2sig |gamma_3| <= {GAMMA3_PLANCK_2SIG:.3e}")
    print(f"IR match: g_1_phys(k_inf) = {G1_INF_PHYS:.4e} | g_2_phys(k_inf) = {G2_INF_PHYS:.4e}")
    print("Sign convention: Euclidean S_E = int sqrt(g) f(R); physical NGFP has g0* > 0, g1* < 0 (gN* > 0, lambda* > 0).")
    print()

    configs = [
        ("A1: S4 T-I const (eta=0)",        8, "Type-I",  "const",            0.0,  0.0, "S4", 0.0),
        ("A2: H4 T-I const (eta=0)",        8, "Type-I",  "const",            0.0,  0.0, "H4", 0.0),
        ("A3: H4 T-I const (eta=-1)",       8, "Type-I",  "const",           -1.0,  0.0, "H4", 0.0),
        ("A4: H4 T-I const (eta=-2)",       8, "Type-I",  "const",           -2.0,  0.0, "H4", 0.0),
        ("A5: H4 T-II const (eta=-1)",      8, "Type-II", "const",           -1.0,  0.0, "H4", 0.0),
        ("B1: S4 T-I SC_kin (eta0=-2)",     8, "Type-I",  "SC_kin",          -2.0,  0.0, "S4", 0.0),
        ("B2: H4 T-I SC_kin (eta0=-2)",     8, "Type-I",  "SC_kin",          -2.0,  0.0, "H4", 0.0),
        ("B3: H4 T-I SC_kin (eta0=-1)",     8, "Type-I",  "SC_kin",          -1.0,  0.0, "H4", 0.0),
        ("B4: H4 T-II SC_kin (eta0=-2)",    8, "Type-II", "SC_kin",          -2.0,  0.0, "H4", 0.0),
        ("C1: S4 T-I SC_2pt (eta0=-2)",     8, "Type-I",  "SC_2pt",          -2.0,  0.0, "S4", 0.0),
        ("C2: H4 T-I SC_2pt (eta0=-2)",     8, "Type-I",  "SC_2pt",          -2.0,  0.0, "H4", 0.0),
        ("C3: H4 T-I SC_2pt (eta0=-1)",     8, "Type-I",  "SC_2pt",          -1.0,  0.0, "H4", 0.0),
        ("C4: H4 T-II SC_2pt (eta0=-2)",    8, "Type-II", "SC_2pt",          -2.0,  0.0, "H4", 0.0),
        ("C5: S4 T-II SC_2pt (eta0=-2)",    8, "Type-II", "SC_2pt",          -2.0,  0.0, "S4", 0.0),
        ("D1: H4 T-I SC_2pt mu=-0.3",       8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
        ("D2: H4 T-I SC_2pt mu=-0.5",       8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.5, "H4", 0.0),
        ("D3: H4 T-I SC_2pt dsplit=+0.4",   8, "Type-I",  "SC_2pt_bimetric", -2.0,  0.0, "H4", 0.4),
        ("D4: H4 T-II SC_2pt mu=-0.3",      8, "Type-II", "SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
    ]

    print("-" * 138)
    print(f"{'Model':<30} | {'g0*':>9} | {'g1*':>9} | {'g2*':>9} | {'g3*':>10} | "
          f"{'g3/g1':>10} | {'gamma3^St':>10} | {'#rel':>4} | {'res':>8}")
    print("-" * 138)

    solved = []
    for cfg in configs:
        label, N, reg, emode, e0, mu, spc, ds = cfg
        g_star, res, thetas, n_rel, eval_eta = solve_fp(N, reg, emode, e0, mu, spc, ds)
        if g_star is None:
            print(f"{label:<30} | {'NO CONV':>9} | {'':>9} | {'':>9} | {'':>10} | {'':>10} | {'':>10} | {'':>4} | {res:>8.1e}", flush=True)
            continue
        g3_g1 = g_star[3] / g_star[1]
        gamma3_st = (g_star[1] * g_star[3]) / (g_star[2]**2) if abs(g_star[2]) > 1e-16 else np.nan
        print(f"{label:<30} | {g_star[0]:>9.5f} | {g_star[1]:>9.5f} | {g_star[2]:>9.5f} | {g_star[3]:>10.2e} | "
              f"{g3_g1:>10.3e} | {gamma3_st:>10.3e} | {n_rel:>4d} | {res:>8.1e}", flush=True)
        solved.append((cfg, g_star, res, thetas, n_rel, eval_eta))

    print("\n" + "=" * 100)
    print("ORDER CONVERGENCE (N = 6, 8, 10) & CRITICAL EXPONENTS")
    print("=" * 100)
    conv_targets = [
        ("H4 T-I const (eta=0)",    "Type-I",  "const",   0.0,  0.0, "H4", 0.0),
        ("H4 T-I const (eta=-1)",   "Type-I",  "const",  -1.0,  0.0, "H4", 0.0),
        ("H4 T-I SC_kin (eta0=-2)", "Type-I",  "SC_kin", -2.0,  0.0, "H4", 0.0),
        ("H4 T-I SC_2pt (eta0=-2)", "Type-I",  "SC_2pt", -2.0,  0.0, "H4", 0.0),
        ("H4 T-II SC_2pt (eta0=-2)","Type-II", "SC_2pt", -2.0,  0.0, "H4", 0.0),
        ("H4 T-I SC_2pt mu=-0.3",   "Type-I",  "SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
    ]
    print(f"{'Model':<26} | {'N':>2} | {'g0*':>9} | {'g1*':>9} | {'g2*':>9} | {'g3/g1':>10} | {'gamma3^St':>10} | {'#rel':>4} | {'theta_1..3'}")
    print("-" * 126)
    for label, reg, emode, e0, mu, spc, ds in conv_targets:
        for N in (6, 8, 10):
            g_star, res, thetas, n_rel, _ = solve_fp(N, reg, emode, e0, mu, spc, ds)
            if g_star is None:
                print(f"{label:<26} | {N:>2d} | NO CONVERGENCE (res={res:.1e})")
                continue
            g3_g1 = g_star[3] / g_star[1]
            gamma3_st = (g_star[1] * g_star[3]) / (g_star[2]**2) if abs(g_star[2]) > 1e-16 else np.nan
            t_str = ", ".join([f"{t.real:+.2f}{t.imag:+.2f}i" if abs(t.imag) > 1e-3 else f"{t.real:+.2f}" for t in thetas[:3]])
            print(f"{label:<26} | {N:>2d} | {g_star[0]:>9.5f} | {g_star[1]:>9.5f} | {g_star[2]:>9.5f} | "
                  f"{g3_g1:>10.3e} | {gamma3_st:>10.3e} | {n_rel:>4d} | {t_str}", flush=True)

    print("\n" + "=" * 100)
    print("PADE [4/4] REAL POLE STRUCTURE & SELF-CONSISTENT eta_h(r) PROFILE")
    print("=" * 100)
    for (label, N, reg, emode, e0, mu, spc, ds), g_star, res, thetas, n_rel, eval_eta in solved:
        poles = analyze_pade(g_star, L=4, M=4)
        p_str = ", ".join([f"{p:+.3f}" for p in poles[:4]]) if poles else "None"
        ev = eval_eta(g_star, [-1.0, 0.0, +1.0])
        print(f"{label:<30} | eta(-1,0,+1)=({ev[0]:+.3f},{ev[1]:+.3f},{ev[2]:+.3f}) | poles: [{p_str}]")

    print("\n" + "=" * 100)
    print("RG FLOW TO k_inf = H_inf & GLOBAL STABILITY ON R in [0, 300 M_St^2]")
    print("=" * 100)
    print(f"{'Model':<30} | {'g3/g1(IR)':>10} | {'gam3^St(IR)':>11} | {'Tens(St)':>9} | {'min fp':>8} | {'min fpp':>9} | {'R_crit/M2':>9} | {'Status'}")
    print("-" * 120)
    for (label, N, reg, emode, e0, mu, spc, ds), g_star, res, thetas, n_rel, eval_eta in solved:
        fl = integrate_to_inflation(g_star, N, reg, emode, e0, mu, spc, ds)
        rc_str = f"{fl['r_crit_m2']:.1f}" if np.isfinite(fl["r_crit_m2"]) else "inf"
        st_str = "FREE" if (fl["ghost_free"] and fl["stable_fp"]) else ("GHOST" if not fl["ghost_free"] else "UNSTAB")
        print(f"{label:<30} | {fl['g3_g1_inf']:>10.2e} | {fl['gamma3_st_inf']:>11.3e} | "
              f"{fl['tension_st']:>8.1e}x | {fl['min_fp']:>8.2f} | {fl['min_fpp']:>9.2f} | {rc_str:>9} | {st_str}")

    print("\nDONE.")


if __name__ == "__main__":
    main()
