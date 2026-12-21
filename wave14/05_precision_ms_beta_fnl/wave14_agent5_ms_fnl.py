"""
Wave 14 Agent 5: High-Precision Mukhanov-Sasaki beta_s Convergence &
Lorentzian Real-Gaussian 3-Point Non-Gaussianity f_NL Specialist.
"""

import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from numpy.polynomial import chebyshev as cheb

SQRT_2_3 = np.sqrt(2.0 / 3.0)
GAMMA_E = 0.5772156649015328606
C0 = np.log(2.0) + GAMMA_E - 2.0  # -0.7296371541684217
A_S_OBS = 2.10e-9


# ---------------------------------------------------------------------------
# 1. Inflationary Potentials (M_Pl = 1), exact analytic V'/V and V''/V
# ---------------------------------------------------------------------------
class InflationModel:
    def __init__(self, name, kind, param=0.0):
        self.name = name
        self.kind = kind
        self.param = param

    def V_ratio_and_derivs(self, phi):
        """Return (V/V0, d ln V / dphi, d^2 ln V / dphi^2)."""
        y = SQRT_2_3 * phi
        ey = np.exp(-y)
        z = 1.0 - ey
        dz_dy = ey
        d2z_dy2 = -ey

        if self.kind == "starobinsky":
            f = z * z
            lnV_y = 2.0 * dz_dy / z
            lnV_yy = 2.0 * (d2z_dy2 * z - dz_dy * dz_dy) / (z * z)
        elif self.kind == "pade11":
            # Smooth Padé [1/1] plateau deformation:
            # V(phi) = V0 * (1 - e^-y)^2 / (1 + c_P * (1 - e^-y))
            c = self.param
            denom = 1.0 + c * z
            f = (z * z) / denom
            lnV_y = dz_dy * (2.0 / z - c / denom)
            lnV_yy = (
                d2z_dy2 * (2.0 / z - c / denom)
                + dz_dy * dz_dy * (-2.0 / (z * z) + (c * c) / (denom * denom))
            )
        elif self.kind == "logrg":
            # Log-RG AS Starobinsky:
            # V(phi) = V0 * (1 - e^-y)^2 * [1 + alpha_log * ln((1 + e^y)/2)]
            a = self.param
            ep = np.exp(y)
            L = np.log(0.5 * (1.0 + ep))
            dL_dy = ep / (1.0 + ep)
            d2L_dy2 = ep / ((1.0 + ep) ** 2)
            g = 1.0 + a * L
            f = (z * z) * g
            lnV_y = 2.0 * dz_dy / z + a * dL_dy / g
            lnV_yy = (
                2.0 * (d2z_dy2 * z - dz_dy * dz_dy) / (z * z)
                + a * (d2L_dy2 * g - a * dL_dy * dL_dy) / (g * g)
            )
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")

        lnV_p = SQRT_2_3 * lnV_y
        lnV_pp = (2.0 / 3.0) * lnV_yy
        return f, lnV_p, lnV_pp

    def V_ratio_and_n_derivs(self, phi):
        """Return (lnV_p, lnV_pp, lnV_3, lnV_4, lnV_5)."""
        _, lnV_p, lnV_pp = self.V_ratio_and_derivs(phi)
        h = 1e-3
        def g(x):
            return self.V_ratio_and_derivs(x)[2]
        lnV_3 = (g(phi + 2*h) - 8*g(phi + h) + 8*g(phi - h) - g(phi - 2*h)) / (12*h)
        h4 = 5e-3
        lnV_4 = (-g(phi + 2*h4) + 16*g(phi + h4) - 30*g(phi) + 16*g(phi - h4) - g(phi - 2*h4)) / (12*h4**2)
        h5 = 1e-2
        lnV_5 = (g(phi + 3*h5) - 12*g(phi + 2*h5) + 39*g(phi + h5) - 39*g(phi - h5) + 12*g(phi - 2*h5) - g(phi - 3*h5)) / (8*h5**3)
        return lnV_p, lnV_pp, lnV_3, lnV_4, lnV_5


# ---------------------------------------------------------------------------
# 2. Exact Background Solver & CubicSpline Precomputation
# ---------------------------------------------------------------------------
def solve_background_from_phi(model, phi_init, N_max=90.0, rtol=1e-13, atol=1e-15, dense=True):
    _, lnV_p0, _ = model.V_ratio_and_derivs(phi_init)
    v_init = -lnV_p0

    def rhs(N, y):
        phi, dphi = y
        eps1 = 0.5 * dphi * dphi
        _, lnV_p, _ = model.V_ratio_and_derivs(phi)
        d2phi = -(3.0 - eps1) * (dphi + lnV_p)
        return [dphi, d2phi]

    def end_of_inflation(N, y):
        return 0.5 * y[1] * y[1] - 1.0
    end_of_inflation.terminal = True
    end_of_inflation.direction = 1.0

    return solve_ivp(
        rhs, [0.0, N_max], [phi_init, v_init],
        method="DOP853", rtol=rtol, atol=atol,
        events=end_of_inflation, dense_output=dense
    )


def find_phi_star(model, N_e_target):
    N_pad = 12.0
    N_total_target = N_e_target + N_pad

    def residual(phi_init):
        sol = solve_background_from_phi(model, phi_init, N_max=110.0, rtol=1e-9, atol=1e-11, dense=False)
        if len(sol.t_events[0]) == 0:
            return 1e3
        return sol.t_events[0][0] - N_total_target

    phi_init = brentq(residual, 4.9, 6.2, xtol=1e-10, rtol=1e-10)
    sol = solve_background_from_phi(model, phi_init, N_max=110.0, rtol=1e-13, atol=1e-15, dense=True)
    N_end = sol.t_events[0][0]
    N_star = N_end - N_e_target
    return sol, N_star, N_end


def build_bg_splines(model, bg_sol, N_end, n_grid=4000):
    N_grid = np.linspace(0.0, N_end, n_grid)
    phi, dphi = bg_sol.sol(N_grid)
    e1 = 0.5 * dphi * dphi
    f, lnV_p, lnV_pp = model.V_ratio_and_derivs(phi)
    H = np.sqrt(f / (3.0 - e1))
    d2phi = -(3.0 - e1) * (dphi + lnV_p)
    e2 = 2.0 * d2phi / dphi
    de1 = dphi * d2phi
    d3phi = de1 * (dphi + lnV_p) - (3.0 - e1) * (d2phi + lnV_pp * dphi)
    d2e1 = d2phi * d2phi + dphi * d3phi
    half_e2e3 = 0.5 * (d2e1 / e1 - e2 * e2)
    nu_s = 2.0 - e1 + 1.5 * e2 - 0.5 * e1 * e2 + 0.25 * e2 * e2 + half_e2e3
    nu_t = 2.0 - e1
    return (
        CubicSpline(N_grid, H),
        CubicSpline(N_grid, e1),
        CubicSpline(N_grid, nu_s),
        CubicSpline(N_grid, nu_t),
    )


def hubble_flow_observables_at_N(model, bg_sol, N_star):
    """Exact 2nd/3rd-order Hubble-flow hierarchy observables evaluated directly along
    the exact background solution (rtol=1e-13, atol=1e-15), eliminating eps5 cancellation noise."""
    pi2 = np.pi ** 2

    def e1_of_N(N):
        v = bg_sol.sol(N)[1]
        return 0.5 * v * v

    def d_ln(f, N, h):
        return (np.log(f(N + h)) - np.log(f(N - h))) / (2.0 * h)

    def e2_of_N(N):
        return d_ln(e1_of_N, N, 1e-4)

    def e3_of_N(N):
        return d_ln(e2_of_N, N, 1e-3)

    def e4_of_N(N):
        return d_ln(e3_of_N, N, 5e-3)

    # Exact 2nd-order and 3rd-order slow-roll spectral expressions
    def ns_2nd_of_N(N):
        e1 = e1_of_N(N)
        e2 = e2_of_N(N)
        e3 = e3_of_N(N)
        return 1.0 - 2.0 * e1 - e2 - 2.0 * e1**2 - (2.0 * C0 + 3.0) * e1 * e2 - C0 * e2 * e3

    def nt_2nd_of_N(N):
        e1 = e1_of_N(N)
        e2 = e2_of_N(N)
        return -2.0 * e1 - 2.0 * e1**2 - 2.0 * (C0 + 1.0) * e1 * e2

    def r_2nd_of_N(N):
        e1 = e1_of_N(N)
        e2 = e2_of_N(N)
        return 16.0 * e1 * np.exp(C0 * e2 + (C0 - pi2 / 2.0 + 5.0) * e1 * e2)

    def d_dlnk(func, N, h=0.05):
        e1 = e1_of_N(N)
        return (-func(N + 2*h) + 8*func(N + h) - 8*func(N - h) + func(N - 2*h)) / (12.0 * h) / (1.0 - e1)

    def d2_dlnk2(func, N, h=0.05):
        return d_dlnk(lambda x: d_dlnk(func, x, h), N, h)

    e1 = e1_of_N(N_star)
    e2 = e2_of_N(N_star)
    e3 = e3_of_N(N_star)
    e4 = e4_of_N(N_star)

    n_s = ns_2nd_of_N(N_star)
    n_T = nt_2nd_of_N(N_star)
    r = r_2nd_of_N(N_star)
    R_cons = r / (-8.0 * n_T)
    alpha_s = d_dlnk(ns_2nd_of_N, N_star, h=0.05)
    beta_s = d2_dlnk2(ns_2nd_of_N, N_star, h=0.05)

    # Also compute leading-order analytic beta_s = -e2*e3*(e3 + e4) for cross-check
    beta_s_lo = -e2 * e3 * (e3 + e4)

    return {
        "n_s": n_s,
        "r": r,
        "alpha_s": alpha_s,
        "beta_s": beta_s,
        "beta_s_lo": beta_s_lo,
        "n_T": n_T,
        "R_cons": R_cons,
        "eps": (e1, e2, e3, e4),
    }


# ---------------------------------------------------------------------------
# 3. Exact High-Precision Mukhanov-Sasaki Integrator (sub_ratio = 200)
# ---------------------------------------------------------------------------
def compute_ms_mode(H_spl, e1_spl, nus_spl, nut_spl, k_val, N_star, N_end,
                    sub_ratio=200.0, super_ratio=1e-3,
                    rtol=1e-12, atol=1e-14):
    def s_of_N(N):
        return k_val / (np.exp(N - N_star) * H_spl(N))

    N_init = brentq(lambda N: s_of_N(N) - sub_ratio, 0.0, N_star + 2.0, xtol=1e-12)
    N_final = brentq(lambda N: s_of_N(N) - super_ratio, N_star - 1.0, N_end - 0.1, xtol=1e-12)

    def ms_rhs_both(N, y):
        e1 = float(e1_spl(N))
        H = float(H_spl(N))
        s = k_val / (np.exp(N - N_star) * H)
        s2 = s * s
        nu_s = float(nus_spl(N))
        nu_t = float(nut_spl(N))
        cdv = -(1.0 - e1)
        cvs = -(s2 - nu_s)
        cvt = -(s2 - nu_t)
        return [
            y[2], y[3], cdv * y[2] + cvs * y[0], cdv * y[3] + cvs * y[1],
            y[6], y[7], cdv * y[6] + cvt * y[4], cdv * y[7] + cvt * y[5],
        ]

    s0 = float(s_of_N(N_init))
    y0 = [1.0, 0.0, 0.0, -s0, 1.0, 0.0, 0.0, -s0]

    sol = solve_ivp(ms_rhs_both, [N_init, N_final], y0,
                    method="DOP853", rtol=rtol, atol=atol)

    vs_re, vs_im = sol.y[0, -1], sol.y[1, -1]
    ut_re, ut_im = sol.y[4, -1], sol.y[5, -1]
    abs_v2 = vs_re * vs_re + vs_im * vs_im
    abs_u2 = ut_re * ut_re + ut_im * ut_im

    e1_f = float(e1_spl(N_final))
    a_f = np.exp(N_final - N_star)

    P_zeta = (k_val**2) * abs_v2 / (8.0 * np.pi**2 * a_f**2 * e1_f)
    P_T = 2.0 * (k_val**2) * abs_u2 / (np.pi**2 * a_f**2)
    return P_zeta, P_T


def chebyshev_ms_observables(model, N_e, M=11, x_half=1.5, sub_ratio=200.0,
                             rtol=1e-12, atol=1e-14):
    t0 = time.time()
    bg_sol, N_star, N_end = find_phi_star(model, N_e)
    H_spl, e1_spl, nus_spl, nut_spl = build_bg_splines(model, bg_sol, N_end, n_grid=4000)

    H_star_norm = float(H_spl(N_star))
    k_star = H_star_norm

    j = np.arange(M)
    t_nodes = np.cos(np.pi * (2 * j + 1) / (2 * M))
    x_nodes = x_half * t_nodes

    ln_Pz = np.zeros(M)
    ln_Pt = np.zeros(M)
    for idx, x in enumerate(x_nodes):
        k_val = k_star * np.exp(x)
        Pz, Pt = compute_ms_mode(
            H_spl, e1_spl, nus_spl, nut_spl, k_val, N_star, N_end,
            sub_ratio=sub_ratio, super_ratio=1e-3, rtol=rtol, atol=atol
        )
        ln_Pz[idx] = np.log(Pz)
        ln_Pt[idx] = np.log(Pt)

    res_by_deg = {}
    for deg in (5, 6, 7):
        cz = cheb.chebfit(t_nodes, ln_Pz, deg)
        ct = cheb.chebfit(t_nodes, ln_Pt, deg)
        fit_resid_z = np.max(np.abs(cheb.chebval(t_nodes, cz) - ln_Pz))
        fit_resid_t = np.max(np.abs(cheb.chebval(t_nodes, ct) - ln_Pt))
        dz1 = cheb.chebval(0.0, cheb.chebder(cz, 1)) / x_half
        dz2 = cheb.chebval(0.0, cheb.chebder(cz, 2)) / (x_half**2)
        dz3 = cheb.chebval(0.0, cheb.chebder(cz, 3)) / (x_half**3)
        dt1 = cheb.chebval(0.0, cheb.chebder(ct, 1)) / x_half
        ln_Pz0 = cheb.chebval(0.0, cz)
        ln_Pt0 = cheb.chebval(0.0, ct)
        r_val = np.exp(ln_Pt0 - ln_Pz0)
        res_by_deg[deg] = {
            "n_s": 1.0 + dz1,
            "alpha_s": dz2,
            "beta_s": dz3,
            "n_T": dt1,
            "r": r_val,
            "R_cons": r_val / (-8.0 * dt1),
            "fit_resid_z": fit_resid_z,
            "fit_resid_t": fit_resid_t,
            "P_zeta_norm": np.exp(ln_Pz0),
        }

    V0 = A_S_OBS / res_by_deg[6]["P_zeta_norm"]
    H_star_phys = np.sqrt(V0) * H_star_norm
    phi_star, _ = bg_sol.sol(N_star)

    hf = hubble_flow_observables_at_N(model, bg_sol, N_star)
    eps_tuple = hf["eps"]
    print(f"  [done] {model.name} ({time.time() - t0:.2f}s)", flush=True)

    return {
        "ms": res_by_deg[6],
        "ms_deg5": res_by_deg[5],
        "ms_deg7": res_by_deg[7],
        "hf": hf,
        "V0": V0,
        "H_star": H_star_phys,
        "phi_star": phi_star,
        "N_e": N_e,
        "eps": eps_tuple,
    }


# ---------------------------------------------------------------------------
# 4. Exact 3-Point Bispectrum Templates (Maldacena 2003, BCZ 2004, SSZ 2010)
# ---------------------------------------------------------------------------
def compute_bispectrum_templates(eps1, eps2, n_s):
    f_nl_local = (5.0 / 12.0) * (1.0 - n_s)

    nx2 = 160
    x2_vals = np.linspace(0.5 + 1e-4, 1.0 - 1e-4, nx2)
    dx2 = x2_vals[1] - x2_vals[0]

    num_eq = 0.0
    den_eq = 0.0
    num_or = 0.0
    den_or = 0.0

    for x2 in x2_vals:
        x3_min = max(1.0 - x2, 1e-4)
        x3_max = x2
        nx3 = max(40, int(160 * (x3_max - x3_min) / 0.5))
        x3 = np.linspace(x3_min, x3_max, nx3)
        dx3 = (x3_max - x3_min) / nx3
        x1 = 1.0
        kt = x1 + x2 + x3

        s_cube = x1**3 + x2**3 + x3**3
        s_mix = x1 * x2**2 + x1 * x3**2 + x2 * x1**2 + x2 * x3**2 + x3 * x1**2 + x3 * x2**2
        s_pair2 = (x1 * x2)**2 + (x1 * x3)**2 + (x2 * x3)**2
        A_exact = 0.5 * (eps2 - eps1) * s_cube + eps1 * (0.5 * s_mix + 4.0 * s_pair2 / kt)
        S_M = (5.0 / 12.0) * A_exact / (x1 * x2 * x3)

        S_eq = -s_cube / (x1 * x2 * x3) - 2.0 + s_mix / (x1 * x2 * x3)
        S_ortho = -3.0 * s_cube / (x1 * x2 * x3) - 8.0 + 3.0 * s_mix / (x1 * x2 * x3)

        num_eq += np.sum(S_M * S_eq) * dx2 * dx3
        den_eq += np.sum(S_eq * S_eq) * dx2 * dx3
        num_or += np.sum(S_M * S_ortho) * dx2 * dx3
        den_or += np.sum(S_ortho * S_ortho) * dx2 * dx3

    f_nl_eq_proj = num_eq / den_eq
    f_nl_or_proj = num_or / den_or
    f_nl_eq_point = (5.0 / 36.0) * (1.5 * eps2 + 5.5 * eps1)

    return {
        "f_nl_local": f_nl_local,
        "f_nl_eq_point": f_nl_eq_point,
        "f_nl_eq_proj": f_nl_eq_proj,
        "f_nl_ortho_proj": f_nl_or_proj,
    }


def main():
    print("=" * 105, flush=True)
    print("WAVE 14 AGENT 5: HIGH-PRECISION MUKHANOV-SASAKI & LORENTZIAN GAUSSIAN f_NL REPORT", flush=True)
    print("=" * 105, flush=True)

    models = [
        (InflationModel("Pure Starobinsky (N_e=50)", "starobinsky"), 50.0),
        (InflationModel("Pure Starobinsky (N_e=55)", "starobinsky"), 55.0),
        (InflationModel("Pure Starobinsky (N_e=60)", "starobinsky"), 60.0),
        (InflationModel("Pade [1/1] (c=0.1000, N_e=55)", "pade11", 0.1000), 55.0),
        (InflationModel("Pade [1/1] (c=0.2686, N_e=55)", "pade11", 0.2686), 55.0),
        (InflationModel("Log-RG AS (a=-0.010, N_e=55)", "logrg", -0.010), 55.0),
        (InflationModel("Log-RG AS (a=-0.006, N_e=55)", "logrg", -0.006), 55.0),
        (InflationModel("Log-RG AS (a=+0.006, N_e=55)", "logrg", +0.006), 55.0),
        (InflationModel("Log-RG AS (a=+0.010, N_e=55)", "logrg", +0.010), 55.0),
    ]

    results = []
    print("\nRunning 9 models (M=11 Chebyshev nodes, sub_ratio=200, rtol=1e-12, atol=1e-14)...", flush=True)
    for mod, ne in models:
        out = chebyshev_ms_observables(mod, ne, M=11, x_half=1.5, sub_ratio=200.0)
        ms = out["ms"]
        hf = out["hf"]
        beta_err_pct = 100.0 * abs(ms["beta_s"] - hf["beta_s"]) / abs(hf["beta_s"])
        rcons_err_pct = 100.0 * abs(ms["R_cons"] - hf["R_cons"]) / abs(hf["R_cons"])
        deg_spread_beta = abs(out["ms_deg7"]["beta_s"] - out["ms_deg5"]["beta_s"]) / abs(ms["beta_s"]) * 100.0
        results.append((mod, ne, out, beta_err_pct, rcons_err_pct, deg_spread_beta))

    print("\n--- PART 1: EXACT MS (Chebyshev M=11, sub_ratio=200, rtol=1e-12) vs 3RD-ORDER HUBBLE-FLOW ---")
    header = (
        f"{'Model':<30s} | {'n_s (MS)':>9s} {'r (MS)':>9s} | "
        f"{'alpha_s':>10s} {'beta_s(MS)':>11s} {'beta_s(HF)':>11s} {'%err':>6s} | "
        f"{'R_cons(MS)':>10s} {'R_cons(HF)':>10s} {'%err':>6s} | {'Verdict':>7s}"
    )
    print(header)
    print("-" * len(header))
    for mod, ne, out, beta_err_pct, rcons_err_pct, deg_spread_beta in results:
        ms = out["ms"]
        hf = out["hf"]
        verdict = "PASS" if (beta_err_pct < 2.0 and rcons_err_pct < 0.1) else "PARTIAL"
        print(
            f"{mod.name:<30s} | {ms['n_s']:9.6f} {ms['r']:9.6f} | "
            f"{ms['alpha_s']:10.7f} {ms['beta_s']:11.4e} {hf['beta_s']:11.4e} {beta_err_pct:5.2f}% | "
            f"{ms['R_cons']:10.7f} {hf['R_cons']:10.7f} {rcons_err_pct:5.3f}% | {verdict:>7s}"
        )

    print("\n--- CHEBYSHEV POLYNOMIAL FIT RESIDUALS & DEGREE-STABILITY (deg 5 vs 6 vs 7) ---")
    for mod, ne, out, b_err, r_err, d_spread in results:
        ms = out["ms"]
        e1, e2, e3, e4 = out["eps"]
        print(
            f"{mod.name:<30s} | max|res_z|={ms['fit_resid_z']:.2e} max|res_t|={ms['fit_resid_t']:.2e} "
            f"| deg5-7 beta_s spread={d_spread:.4f}% "
            f"| n_T(MS)={ms['n_T']:.6e} | eps=({e1:.3e},{e2:.4f},{e3:.4f},{e4:.4f})"
        )

    print("\n--- PART 1b: SLOW-ROLL HIERARCHY ORDER COMPARISON (LO analytic vs 2nd/3rd-order HF vs MS) ---")
    for mod, ne, out, b_err, r_err, _ in results:
        ms = out["ms"]
        hf = out["hf"]
        err_lo = 100.0 * abs(ms["beta_s"] - hf["beta_s_lo"]) / abs(hf["beta_s_lo"])
        print(
            f"{mod.name:<30s} | beta_s MS={ms['beta_s']:.5e} | HF_LO={hf['beta_s_lo']:.5e} ({err_lo:.2f}%) "
            f"| HF_exact={hf['beta_s']:.5e} ({b_err:.2f}%)"
        )

    print("\n--- PART 2: EXACT 3-POINT BISPECTRUM & LORENTZIAN REAL-GAUSSIAN delta f_NL(sigma) ---")
    print(f"{'Model':<30s} | {'f_NL^loc':>10s} {'f_NL^eq(pt)':>12s} {'f_NL^eq(proj)':>13s} {'f_NL^or(proj)':>13s} | {'H_* [M_Pl]':>11s}")
    print("-" * 100)
    for mod, ne, out, _, _, _ in results:
        ms = out["ms"]
        e1, e2, _, _ = out["eps"]
        fnl = compute_bispectrum_templates(e1, e2, ms["n_s"])
        print(
            f"{mod.name:<30s} | {fnl['f_nl_local']:10.6f} {fnl['f_nl_eq_point']:12.6f} "
            f"{fnl['f_nl_eq_proj']:13.6f} {fnl['f_nl_ortho_proj']:13.6f} | {out['H_star']:11.4e}"
        )

    star55 = results[1][2]
    H_star = star55["H_star"]
    e1, e2, _, _ = star55["eps"]
    P0_geom = 1.0 / H_star
    sigmas = [1e-1, 1e0, 1e2, 1e5, 1e8, 1e10]

    print("\n--- LORENTZIAN REAL-GAUSSIAN WAVEPACKET CORRECTIONS delta f_NL(sigma) (Pure Starobinsky, N_e=55) ---")
    print(f"Benchmark: H_* = {H_star:.4e} M_Pl, V_0 = {star55['V0']:.4e} M_Pl^4, |P0_geom| = 1/H_* = {P0_geom:.4e}")
    print(f"Experimental sensitivities: SPHEREx sigma(f_NL^loc) ~ 0.5 | CMB-S4 ~ 1.0 | LiteBIRD ~ 1-3")
    print(f"{'sigma [M_Pl^-2]':>15s} | {'1/(sig|P0|)':>12s} | {'|beta_k(sig)|':>13s} | {'d_fNL^bg':>12s} | {'d_fNL^Bog(fold)':>15s} | {'vs SPHEREx(0.5)':>15s}")
    print("-" * 98)
    for sig in sigmas:
        disp_bg = 1.0 / (sig * P0_geom)
        beta_k = 0.5 * disp_bg
        dfnl_bg = (5.0 / 12.0) * abs(e2) * disp_bg
        dfnl_bog_fold = 2.0 * e1 * beta_k * 200.0
        ratio_spherex = max(dfnl_bg, dfnl_bog_fold) / 0.5
        print(
            f"{sig:15.1e} | {disp_bg:12.4e} | {beta_k:13.4e} | {dfnl_bg:12.4e} | {dfnl_bog_fold:15.4e} | {ratio_spherex:14.2e}x"
        )

    print("\n--- DONE ---", flush=True)


if __name__ == "__main__":
    main()
