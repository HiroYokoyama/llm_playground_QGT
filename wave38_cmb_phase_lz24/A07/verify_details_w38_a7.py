"""
Precision follow-up checks for Wave 38 Track A7:
1. Exact parameter values hitting P-ACT-LB 1sigma (0.9709) and mean (0.9743)
   for (a) c_3 < 0, (c) xi_4 < 0, (d) c_6 > 0, plus exact instability locations.
2. Exact leading-order analytical check for K-inflation u_* -> 0.
3. Verify c_s(chi_end) <= 0.9137 constraint in K-inflation (maximum allowed u_*).
"""

import json
import numpy as np
from scipy import integrate, optimize
import eft_operators_w38_a7 as a7

PACTLB_MEAN = 0.9743
PACTLB_1SIG = 0.9709


def solve_fR_target(N, ns_target):
    def ns_minus_target(beta):
        # Quick call to get observables
        def Vp_over_V(x):
            return np.sqrt(2.0 / 3.0) * (1.0 - beta * x**2) / (x + 2.0 * beta * x**2)
        def eps_of_x(x):
            return 0.5 * Vp_over_V(x) ** 2
        def eta_of_x(x):
            y = 1.0 + 2.0 * x + 3.0 * beta * x**2
            dx_dchi = np.sqrt(2.0 / 3.0) * y / (2.0 + 6.0 * beta * x)
            num = -2.0 * beta * x * (x + 2.0 * beta * x**2) - (1.0 - beta * x**2) * (1.0 + 4.0 * beta * x)
            den = (x + 2.0 * beta * x**2) ** 2
            d_vpv_dx = np.sqrt(2.0 / 3.0) * num / den
            vpv = Vp_over_V(x)
            return d_vpv_dx * dx_dchi + vpv**2
        def dN_dx(x):
            y = 1.0 + 2.0 * x + 3.0 * beta * x**2
            return 3.0 * x * (1.0 + 2.0 * beta * x) * (1.0 + 3.0 * beta * x) / ((1.0 - beta * x**2) * y)

        x_end = optimize.brentq(lambda x: eps_of_x(x) - 1.0, 0.05, 2.0)
        x_star = optimize.brentq(
            lambda x: integrate.quad(dN_dx, x_end, x, epsabs=1e-10, epsrel=1e-10, limit=200)[0] - N,
            x_end + 1e-4, 200.0,
        )
        ns = 1.0 - 6.0 * eps_of_x(x_star) + 2.0 * eta_of_x(x_star)
        return ns - ns_target

    beta_sol = optimize.brentq(ns_minus_target, -3e-4, 0.0, xtol=1e-10)
    # Recompute details
    def Vp_over_V(x):
        return np.sqrt(2.0 / 3.0) * (1.0 - beta_sol * x**2) / (x + 2.0 * beta_sol * x**2)
    def eps_of_x(x):
        return 0.5 * Vp_over_V(x) ** 2
    def dN_dx(x):
        y = 1.0 + 2.0 * x + 3.0 * beta_sol * x**2
        return 3.0 * x * (1.0 + 2.0 * beta_sol * x) * (1.0 + 3.0 * beta_sol * x) / ((1.0 - beta_sol * x**2) * y)

    x_end = optimize.brentq(lambda x: eps_of_x(x) - 1.0, 0.05, 2.0)
    x_star = optimize.brentq(
        lambda x: integrate.quad(dN_dx, x_end, x, epsabs=1e-10, epsrel=1e-10, limit=200)[0] - N,
        x_end + 1e-4, 200.0,
    )
    x_crit = 1.0 / (3.0 * abs(beta_sol))
    x_zero = 1.0 / (2.0 * abs(beta_sol))
    y_star = 1.0 + 2.0 * x_star + 3.0 * beta_sol * x_star**2
    y_crit = 1.0 + 2.0 * x_crit + 3.0 * beta_sol * x_crit**2
    chi_star = np.sqrt(1.5) * np.log(y_star)
    chi_crit = np.sqrt(1.5) * np.log(y_crit)
    return {
        "beta": float(beta_sol),
        "x_star": float(x_star),
        "delta_eft_star": float(abs(beta_sol * x_star)),
        "r": float(16.0 * eps_of_x(x_star)),
        "x_crit_fpp0": float(x_crit),
        "x_zero_V0": float(x_zero),
        "chi_star": float(chi_star),
        "chi_crit_fpp0": float(chi_crit),
        "delta_chi_to_tachyon": float(chi_crit - chi_star),
    }


def solve_c6_target(N, ns_target):
    base = a7.analyze_starobinsky_baseline()[f"N={N}"]
    V_star_0 = a7.starobinsky_V(base["chi_star"], 1.0)
    chi_star_0 = base["chi_star"]

    def ns_minus_target(delta_0):
        k = delta_0 * V_star_0 / (chi_star_0**6)
        V = lambda c: a7.starobinsky_V(c, 1.0) + k * c**6
        dV = lambda c: a7.starobinsky_dV(c, 1.0) + 6.0 * k * c**5
        d2V = lambda c: a7.starobinsky_d2V(c, 1.0) + 30.0 * k * c**4
        res = a7.find_chi_star_and_end(V, dV, d2V, N, chi_min=0.1, chi_max=10.0)
        return res["n_s"] - ns_target

    d_sol = optimize.brentq(ns_minus_target, 0.0, 0.015, xtol=1e-10)
    k = d_sol * V_star_0 / (chi_star_0**6)
    V = lambda c: a7.starobinsky_V(c, 1.0) + k * c**6
    dV = lambda c: a7.starobinsky_dV(c, 1.0) + 6.0 * k * c**5
    d2V = lambda c: a7.starobinsky_d2V(c, 1.0) + 30.0 * k * c**4
    res = a7.find_chi_star_and_end(V, dV, d2V, N, chi_min=0.1, chi_max=10.0)
    res["delta_eft_star"] = float(k * res["chi_star"] ** 6 / a7.starobinsky_V(res["chi_star"], 1.0))
    res["k_over_M2"] = float(k)
    res["c6_over_Lambda2_given_M"] = float(k * base["M_over_MP"] ** 2)
    return res


def solve_xi4_target(N, ns_target, xi_2=1e4):
    def get_res(gamma):
        def F_of_z(z):
            return 1.0 + z + gamma * z**2
        def dchi_dz(z):
            f = F_of_z(z)
            return np.sqrt(1.0 / (4.0 * xi_2 * z * f) + 1.5 * ((1.0 + 2.0 * gamma * z) / f) ** 2)
        def Vp_over_V(z):
            f = F_of_z(z)
            return (2.0 * (1.0 - gamma * z**2) / (z * f)) / dchi_dz(z)
        def eps_of_z(z):
            return 0.5 * Vp_over_V(z) ** 2
        def eta_of_z(z):
            dz = max(1e-6, z * 1e-5)
            d_vpv_dchi = (Vp_over_V(z + dz) - Vp_over_V(z - dz)) / (2.0 * dz * dchi_dz(z))
            return d_vpv_dchi + Vp_over_V(z) ** 2
        def dN_dz(z):
            return dchi_dz(z) / Vp_over_V(z)

        z_end = optimize.brentq(lambda z: eps_of_z(z) - 1.0, 0.05, 5.0)
        z_star = optimize.brentq(
            lambda z: integrate.quad(dN_dz, z_end, z, epsabs=1e-9, epsrel=1e-9, limit=200)[0] - N,
            z_end + 1e-4, 500.0,
        )
        eps = eps_of_z(z_star)
        eta = eta_of_z(z_star)
        ns = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        z_pole = (1.0 + np.sqrt(1.0 + 4.0 * abs(gamma))) / (2.0 * abs(gamma))
        return ns, r, z_star, z_pole

    g_sol = optimize.brentq(lambda g: get_res(g)[0] - ns_target, -1e-4, 0.0, xtol=1e-10)
    ns, r, z_star, z_pole = get_res(g_sol)
    return {
        "gamma": float(g_sol),
        "z_star": float(z_star),
        "delta_eft_star": float(abs(g_sol * z_star)),
        "r": float(r),
        "z_pole_F0": float(z_pole),
        "ratio_z_pole_to_z_star": float(z_pole / z_star),
    }


def check_kinflation_small_u(N=55):
    """Exact small-u slope dn_s/du_* via exact slow-roll solver."""
    base = a7.analyze_starobinsky_baseline()[f"N={N}"]
    M = base["M_over_MP"]
    V0 = a7.starobinsky_V(base["chi_star"], M)
    X0 = base["eps_V"] * V0 / 3.0

    # Compare u_* = 0 vs u_* = 1e-4
    # Analytical leading-order prediction at fixed N_* on Starobinsky:
    #   dN/dchi = -(V/V')(1 + 2u) with u = kappa * eps_V * V / 3.
    #   Because u is proportional to eps_V ∝ exp(-2 sqrt(2/3) chi),
    #   the integral int_{chi_end}^{chi_*} (V/V') * 2u dchi is a CONSTANT of order u_end * const
    #   dominated near chi_end!
    #   Actually, check: (V/V') * eps_V = (1/2) V'/V, which integrates to (1/2) ln(V_*/V_end) ~ O(1)!
    #   Wait: let's compute the exact numerical breakdown!
    results = {}
    for u_t in [0.0, 1e-4, 1e-3, 1e-2, 0.0548845]:
        if u_t == 0.0:
            results["u=0"] = {"u_star": 0.0, "n_s": base["n_s"], "eps": base["eps_V"], "eta_H": 4*base["eps_V"]-2*base["eta_V"], "s": 0.0}
            continue
        kappa = u_t / X0
        def u_of_chi(chi):
            v = a7.starobinsky_V(chi, M)
            dv = a7.starobinsky_dV(chi, M)
            def eq(u):
                X = u / kappa
                return 6.0 * (v + X * (1.0 + 3.0 * u)) * X * (1.0 + 2.0 * u) ** 2 - dv**2
            u_hi = max(1e-6, u_t * 5.0)
            while eq(u_hi) < 0:
                u_hi *= 4.0
            return optimize.brentq(eq, 0.0, u_hi, xtol=1e-13, rtol=1e-13)
        def eps_of_chi(chi):
            u = u_of_chi(chi)
            X = u / kappa
            v = a7.starobinsky_V(chi, M)
            return X * (1.0 + 2.0 * u) / ((v + X * (1.0 + 3.0 * u)) / 3.0)
        def dN_dchi(chi):
            u = u_of_chi(chi)
            X = u / kappa
            v = a7.starobinsky_V(chi, M)
            return np.sqrt((v + X * (1.0 + 3.0 * u)) / 3.0) / np.sqrt(2.0 * X)
        chi_end = optimize.brentq(lambda c: eps_of_chi(c) - 1.0, 1e-3, 3.0, xtol=1e-11)
        chi_star = optimize.brentq(lambda c: integrate.quad(dN_dchi, chi_end, c, epsabs=1e-10, epsrel=1e-10, limit=200)[0] - N, chi_end + 0.5, 8.5, xtol=1e-11)
        dc = 1e-4
        dN_0 = dN_dchi(chi_star) * 2.0 * dc
        e_0 = eps_of_chi(chi_star)
        u_0 = u_of_chi(chi_star)
        eta_H = -(np.log(eps_of_chi(chi_star + dc)) - np.log(eps_of_chi(chi_star - dc))) / dN_0
        cs = lambda u: np.sqrt((1.0 + 2.0 * u) / (1.0 + 6.0 * u))
        s_cs = -(np.log(cs(u_of_chi(chi_star + dc))) - np.log(cs(u_of_chi(chi_star - dc)))) / dN_0
        ns = 1.0 - 2.0 * e_0 - eta_H - s_cs
        results[f"u_target={u_t}"] = {
            "u_star": float(u_0),
            "u_end": float(u_of_chi(chi_end)),
            "c_s_star": float(cs(u_0)),
            "c_s_end": float(cs(u_of_chi(chi_end))),
            "chi_star": float(chi_star),
            "chi_end": float(chi_end),
            "n_s": float(ns),
            "delta_ns": float(ns - base["n_s"]),
            "eps_H": float(e_0),
            "eta_H": float(eta_H),
            "s_cs": float(s_cs),
        }
    return results


def main():
    out = {"targets": {}, "kinflation_small_u_N55": check_kinflation_small_u(55)}
    for N in [50, 55, 60]:
        out["targets"][f"N={N}"] = {
            "fR_c3_neg_to_0p9709": solve_fR_target(N, PACTLB_1SIG),
            "fR_c3_neg_to_0p9743": solve_fR_target(N, PACTLB_MEAN),
            "xi4_neg_to_0p9709": solve_xi4_target(N, PACTLB_1SIG),
            "xi4_neg_to_0p9743": solve_xi4_target(N, PACTLB_MEAN),
            "c6_pos_to_0p9709": solve_c6_target(N, PACTLB_1SIG),
            "c6_pos_to_0p9743": solve_c6_target(N, PACTLB_MEAN),
        }
    with open("verify_targets_w38_a7.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== TARGET POINTS TO REACH P-ACT-LB (0.9709 / 0.9743) ===")
    for k, v in out["targets"].items():
        print(f"\n[{k}]")
        for tname, d in v.items():
            print(f"  {tname}: {d}")

    print("\n=== K-INFLATION SMALL-u BREAKDOWN (N=55) ===")
    for k, v in out["kinflation_small_u_N55"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
