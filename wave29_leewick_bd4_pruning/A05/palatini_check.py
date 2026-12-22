import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

TWO_B = np.sqrt(2.0 / 3.0)
N_S_PACT_DR6, SIG_PACT_DR6 = 0.9709, 0.0038
N_S_PACT_LB, SIG_PACT_LB = 0.9743, 0.0034
A_S_OBS = 2.1e-9
SIG_R_LITEBIRD = 0.001

def starobinsky_ref(N_star):
    def eom(N, y):
        phi, dp = y
        eps = 0.5 * dp * dp
        em = np.exp(-TWO_B * phi)
        return [dp, -(3.0 - eps) * (dp + 2.0 * TWO_B * em / (1.0 - em))]
    def eps_end(N, y):
        return 1.0 - 0.5 * y[1]**2
    eps_end.terminal = True
    eps_end.direction = -1
    sol = solve_ivp(eom, (0.0, 120.0), [5.8, -0.005], events=eps_end, dense_output=True, rtol=1e-11, atol=1e-13)
    N_k = sol.t[-1] - N_star
    def obs(Ne):
        phi, dp = sol.sol(Ne)
        eps = 0.5 * dp * dp
        em = np.exp(-TWO_B * phi)
        V = (1.0 - em)**2
        H2 = V / (3.0 - eps)
        return eps, 16.0 * eps, np.log(H2 / (8.0 * np.pi**2 * eps))
    dN = 0.1
    e0, r0, l0 = obs(N_k)
    _, _, lm = obs(N_k - dN)
    _, _, lp = obs(N_k + dN)
    ns = 1.0 + (lp - lm) / (2.0 * dN * (1.0 - e0))
    alpha_s = (lp - 2.0 * l0 + lm) / (dN * (1.0 - e0))**2
    return {"N_star": N_star, "n_s": float(ns), "r": float(r0), "alpha_s": float(alpha_s)}

def palatini_exact(N_star, lam, xi, alpha):
    # Variable z = xi * h^2 (dimensionless) avoids floating-point cancellation at huge xi or alpha!
    # Let c = 4 * alpha * lam / xi^2
    # V_E(z) = (lam / (4 xi^2)) * z^2 / ((1 + z)^2 + c z^2)
    # (dchi/dz)^2 = G_hh * (dh/dz)^2 = [ (1 + z) / ((1+z)^2 + c z^2) ] * [ 1 / (4 xi z) ]
    # Notice exact analytical identity:
    #   d ln V / dz = 2 / [ z ( (1+z)^2 + c z^2 ) ] * (1 + z)
    # Check: d/dz [ z^2 / D ] = [ 2z D - z^2 (2(1+z) + 2c z) ] / D^2 = 2z (1+z) / D^2!
    # Exact! No cancellation!
    c = 4.0 * alpha * lam / (xi * xi)
    V0 = lam / (4.0 * xi * xi)

    def D_of(z):
        return (1.0 + z)**2 + c * z * z

    def V_of(z):
        return V0 * z * z / D_of(z)

    def eps_of(z):
        # eps = 0.5 * (d ln V / dz)^2 / (dchi/dz)^2
        #     = 0.5 * [ 2(1+z) / (z D) ]^2 * [ 4 xi z D / (1+z) ]
        #     = 8 xi (1 + z) / (z D)
        return 8.0 * xi * (1.0 + z) / (z * D_of(z))

    def dN_dz_fn(z):
        # dN/dz = (dchi/dz)^2 / (d ln V / dz)
        #       = [ (1+z) / (4 xi z D) ] / [ 2(1+z) / (z D) ]
        #       = 1 / (8 xi)   <-- WAIT A SECOND!! THAT'S EXACT: N(z) = (z - z_end) / (8 xi)!!
        return 1.0 / (8.0 * xi)

    # Double-check that miraculous exact identity in Palatini Higgs-R^2!
    # dlnV/dz = 2(1+z)/(z D), (dchi/dz)^2 = (1+z)/(4 xi z D).
    # Ratio: dN/dz = [(1+z)/(4 xi z D)] / [2(1+z)/(z D)] = 1 / (8 xi)!
    # So N_* = (z_* - z_end) / (8 xi) => z_* = z_end + 8 xi N_*!
    # Exact analytic solution for ALL (xi, alpha, lam)!

    # Find z_end where eps(z_end) = 1: 8 xi (1 + z) = z ((1+z)^2 + c z^2)
    def f_end(z):
        return eps_of(z) - 1.0
    z_lo = 1e-4
    z_hi = max(10.0 * (8.0 * xi)**0.5, 1e3)
    while f_end(z_hi) > 0:
        z_hi *= 10.0
    z_end = brentq(f_end, z_lo, z_hi, xtol=1e-12)

    z_k = z_end + 8.0 * xi * N_star
    eps_k = eps_of(z_k)
    # Exact d(ln eps)/dN = (d ln eps / dz) * (8 xi)
    # ln eps = ln(8 xi) + ln(1+z) - ln z - ln D
    def dln_eps_dN(z):
        D = D_of(z)
        Dp = 2.0 * (1.0 + z) + 2.0 * c * z
        return 8.0 * xi * (1.0 / (1.0 + z) - 1.0 / z - Dp / D)

    # Exact slow-roll eta_V from eps_2 = d ln eps / dN = 4 eps - 2 eta => eta = 2 eps - 0.5 eps_2
    eps2_k = -dln_eps_dN(z_k)
    eta_k = 2.0 * eps_k - 0.5 * eps2_k
    ns = 1.0 - 2.0 * eps_k - eps2_k
    r = 16.0 * eps_k

    # alpha_s = d n_s / d ln k = - d n_s / dN_back
    dz = z_k * 1e-5
    deps2_dN_back = -(dln_eps_dN(z_k + dz) - dln_eps_dN(z_k - dz)) / (2.0 * dz) * (8.0 * xi)
    alpha_s = -(-2.0 * eps_k * eps2_k - deps2_dN_back)

    A_s_k = V_of(z_k) / (24.0 * np.pi**2 * eps_k)
    return {
        "N_star": float(N_star),
        "xi": float(xi),
        "lam": float(lam),
        "alpha_R2": float(alpha),
        "c_ratio_4alam_xi2": float(c),
        "z_end": float(z_end),
        "z_star": float(z_k),
        "n_s": float(ns),
        "r": float(r),
        "alpha_s": float(alpha_s),
        "A_s_computed": float(A_s_k),
    }

def main():
    st55 = starobinsky_ref(55.0)
    st60 = starobinsky_ref(60.0)
    print("=== EXACT Analytic Palatini vs Metric Higgs-R^2 ===")
    # Check exact CMB amplitude:
    # A_s = V / (24 pi^2 eps) = [lam z^2 / (4 xi^2 D)] / [24 pi^2 * 8 xi (1+z) / (z D)]
    #     = lam z^3 / (768 pi^2 xi^3 (1+z))  ~  lam (8 N_*)^3 / (768 pi^2 * 8 N_*) = lam N_*^2 / (12 pi^2 xi)
    # Wait: D cancels completely in A_s!! So xi is fixed by A_s = lam N_*^2 / (12 pi^2 xi) ONLY when c << 1;
    # for large c, r = 16 eps ~ 2 / (xi N_*^2 (1 + c))!
    # Wait: check A_s when z >> 1:
    #   z = 8 xi N_* => lam z^2 / (768 pi^2 xi^3) = lam * 64 xi^2 N_*^2 / (768 pi^2 xi^3) = lam N_*^2 / (12 pi^2 xi)
    #   That gives xi_CMB = lam N_*^2 / (12 pi^2 A_s) = 0.01 * 55^2 / (12 pi^2 * 2.1e-9) = 1.217e8 (for lam=0.01)!
    #   Wait: if alpha > 0, D cancels in A_s, so A_s = lam N_*^2 / (12 pi^2 xi) is INDEPENDENT of alpha!
    #   Wait: let's check V/(24 pi^2 eps) directly: V ~ lam/(4 xi^2 (1+c)), eps ~ 1/(8 xi N_*^2 (1+c))!
    #   YES! (1+c) cancels in A_s, and suppresses r by 1/(1+c)!
    rows = []
    configs = [
        ("Palatini_Higgs_CMB", 1.217e8, 0.0, 0.01),
        ("Palatini_Higgs_R2_c1", 1.217e8, 3.70e17, 0.01),
        ("Palatini_Higgs_R2_c10", 1.217e8, 3.70e18, 0.01),
        ("Palatini_Higgs_R2_xi1e5_lam1e-5", 1.217e5, 1.0e14, 1e-5),
        ("Palatini_Higgs_R2_xi1e4_lam1e-6", 1.217e4, 1.0e14, 1e-6),
        ("Palatini_Higgs_R2_xi1e3_alpha4.9e8", 1.0e3, 4.93e8, 0.01),
    ]
    for N_s, st_ref in [(55.0, st55), (60.0, st60)]:
        for name, xi_p, alpha_p, lam_p in configs:
            res = palatini_exact(N_s, lam=lam_p, xi=xi_p, alpha=alpha_p)
            res["model"] = name
            res["delta_r_vs_star"] = res["r"] - st_ref["r"]
            res["tension_PACT_DR6_sigma"] = (res["n_s"] - N_S_PACT_DR6) / SIG_PACT_DR6
            res["tension_PACT_LB_sigma"] = (res["n_s"] - N_S_PACT_LB) / SIG_PACT_LB
            res["litebird_distinguishable"] = abs(res["delta_r_vs_star"]) >= 2.0 * SIG_R_LITEBIRD
            res["resolves_PACT_LB_1p5sig"] = abs(res["tension_PACT_LB_sigma"]) <= 1.5
            rows.append(res)
            print(f"  N_*={N_s:4.1f} | {name:34s} | n_s={res['n_s']:.5f}, r={res['r']:.2e}, "
                  f"alpha_s={res['alpha_s']:.6f}, dr_star={res['delta_r_vs_star']:+.5f}, "
                  f"A_s={res['A_s_computed']:.2e}, LB={res['tension_PACT_LB_sigma']:+.2f}sig")

    with open("palatini_vs_metric.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open("palatini_vs_metric.json", "w") as f:
        json.dump({"starobinsky_N55": st55, "starobinsky_N60": st60, "palatini_rows": rows}, f, indent=2)
    print("\nSaved palatini_vs_metric.csv and palatini_vs_metric.json")

if __name__ == "__main__":
    main()
