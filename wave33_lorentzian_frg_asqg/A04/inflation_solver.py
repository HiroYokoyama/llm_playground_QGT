"""
Wave 33 Track A4: Exact Einstein-frame conversion & full Klein-Gordon + slow-roll
inflation solver for dynamically generated FRG f(R) vs Starobinsky & Wave 32 delta-models.

Units: M_P = 1.
Exact background ODE in e-folds N:
  phi'' + (3 - 0.5 phi'^2) (phi' + V'(phi)/V(phi)) = 0
End of inflation: eps_H = 0.5 phi'^2 = 1.
"""

import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from frg_flows import (
    G_N, A_S_COBE, beta_frg_3d, compute_delta_eff
)

# P-ACT-LB 1-sigma constraint
NS_PACTLB_MEAN = 0.9743
NS_PACTLB_SIG = 0.0034


def make_fR_model(mode, alpha_R_star, R_star, delta_const=0.0,
                  p_scale=0.5, chi=1.0, xi=0.0, sign_sm=+1.0, omega_eh=0.0):
    """
    Returns callable f_and_fp(R) -> (f(R), f'(R), f''(R)) using exact analytic chain rule
    for both phenomenological power-law and dynamically generated FRG f(R).
    """
    if mode == "power_law":
        d = delta_const

        def f_tuple(R):
            ratio = R_star / R
            fac = alpha_R_star * (ratio ** d)
            f = 0.5 * R + fac * (R ** 2)
            fp = 0.5 + (2.0 - d) * fac * R
            fpp = (2.0 - d) * (1.0 - d) * fac
            return f, fp, fpp

        return f_tuple

    elif mode == "frg_dynamical":
        # Exact local RG-improved running anchored at R_star (k_* = chi * R_*^p or chi * H_*)
        # For k/M_P << 1, G(k) = G_N / (1 + omega_eh G_N k^2), Lambda(k) ~ 0,
        # and alpha_R(k) satisfies d alpha_R / d ln k = beta_alpha(g(k), lam(k), alpha_R(k)).
        k_star = chi * (R_star ** p_scale) if p_scale > 0 else chi * np.sqrt(R_star / 12.0)

        def f_tuple(R):
            k = k_star * ((R / R_star) ** p_scale)
            ln_ratio = np.log(k / k_star)
            g_k = G_N * k ** 2 / (1.0 + omega_eh * G_N * k ** 2)
            lam_k = 0.0
            # First-order accurate integrated running (exact to ~1e-20 since |beta/alpha| ~ 1e-11!)
            bg, bl, ba = beta_frg_3d(np.log(k), [g_k, lam_k, alpha_R_star],
                                     include_sm=True, xi_fixed=xi, sign_sm=sign_sm)
            alpha_k = alpha_R_star + ba * ln_ratio

            # EH RG-improvement factor (1 + omega_eh G_N k^2)
            eh_imp = omega_eh * G_N * k ** 2
            eh_imp_p = eh_imp * (2.0 * p_scale / R)
            eh_imp_pp = eh_imp * (2.0 * p_scale * (2.0 * p_scale - 1.0) / (R ** 2))

            # f(R) = 0.5 * R * (1 + eh_imp) + alpha_k * R^2
            f = 0.5 * R * (1.0 + eh_imp) + alpha_k * (R ** 2)
            fp = (0.5 * (1.0 + eh_imp) + 0.5 * R * eh_imp_p
                  + 2.0 * alpha_k * R + p_scale * ba * R)
            fpp = (eh_imp_p + 0.5 * R * eh_imp_pp
                   + 2.0 * alpha_k + 3.0 * p_scale * ba)
            return f, fp, fpp

        return f_tuple

    raise ValueError(f"Unknown mode: {mode}")


def einstein_frame_V_and_derivs(R, f_tuple):
    """
    Exact conformal transformation for any f(R):
      phi(R) = sqrt(3/2) * ln(2 f'(R))
      V(R)   = (R f'(R) - f(R)) / (4 [f'(R)]^2)
    Exact analytic derivatives w.r.t. phi via dphi/dR = sqrt(3/2) f''/f':
      V_phi  = (2 f(R) - R f'(R)) / (2 sqrt(6) [f'(R)]^2)
      V_phiphi = [f'(R)/(3 f''(R))] * (1 - ...)  [computed via exact chain rule!]
    """
    f, fp, fpp = f_tuple(R)
    phi = np.sqrt(1.5) * np.log(2.0 * fp)
    V = (R * fp - f) / (4.0 * fp ** 2)
    # Check identity: dV/dR = (R f'' f' - 2 (R f' - f) f'') / (4 f'^3) = f'' (2 f - R f') / (4 f'^3)
    # Dividing by dphi/dR = sqrt(3/2) f'' / f':
    V_phi = (2.0 * f - R * fp) / (2.0 * np.sqrt(6.0) * fp ** 2)
    # d(V_phi)/dR = [(-R f'' + f') f'^2 - (2 f - R f') 2 f' f''] / (2 sqrt(6) f'^4)
    #             = [f'^2 + f'' (R f' - 4 f)] / (2 sqrt(6) f'^3)
    # Dividing by dphi/dR = sqrt(3/2) f'' / f':
    dVphi_dR = (fp ** 2 + fpp * (R * fp - 4.0 * f)) / (2.0 * np.sqrt(6.0) * fp ** 3)
    V_pp = dVphi_dR / (np.sqrt(1.5) * fpp / fp)
    return phi, V, V_phi, V_pp


def build_phi_to_R_interpolator(f_tuple, R_min=1e-13, R_max=1e-7, n_pts=4000):
    """Build monotonic R(phi) spline across the entire inflationary & reheating range."""
    R_grid = np.geomspace(R_min, R_max, n_pts)
    phi_grid = np.empty_like(R_grid)
    for i, R in enumerate(R_grid):
        _, fp, _ = f_tuple(R)
        phi_grid[i] = np.sqrt(1.5) * np.log(2.0 * fp)
    # Ensure strict monotonicity (filter out any non-increasing tail near R_max for delta > 0)
    mask = np.ones_like(phi_grid, dtype=bool)
    for i in range(1, len(phi_grid)):
        if phi_grid[i] <= phi_grid[i - 1]:
            mask[i:] = False
            break
    phi_grid = phi_grid[mask]
    R_grid = R_grid[mask]
    return CubicSpline(phi_grid, np.log(R_grid)), float(phi_grid[0]), float(phi_grid[-1])


def solve_inflation(f_tuple, N_targets=(50, 55, 58), label="model"):
    """
    Integrate the FULL Klein-Gordon + Friedmann background ODEs (no slow-roll approx,
    no kination!) and extract both exact slow-roll and exact Hubble-flow observables.
    """
    # Rough Starobinsky scale to bracket R_grid nicely
    f0, fp0, fpp0 = f_tuple(5e-10)
    alpha_est = 0.5 * fpp0
    R_scale = 1.0 / (12.0 * alpha_est)
    R_to_phi_spline, phi_min, phi_max = build_phi_to_R_interpolator(
        f_tuple, R_min=1e-5 * R_scale, R_max=500.0 * R_scale, n_pts=4000
    )

    def V_funcs(phi):
        R = np.exp(float(R_to_phi_spline(phi)))
        _, V, V_p, V_pp = einstein_frame_V_and_derivs(R, f_tuple)
        return V, V_p, V_pp, R

    def V_triple_prime(phi):
        h = 1e-4
        _, _, Vpp_p, _ = V_funcs(phi + h)
        _, _, Vpp_m, _ = V_funcs(phi - h)
        return (Vpp_p - Vpp_m) / (2.0 * h)

    # Start on attractor slow-roll trajectory high enough to get > 70 e-folds
    phi_init = min(6.8, phi_max - 0.05)
    _, V_i, Vp_i, _ = V_funcs(phi_init)
    dphi_init = -Vp_i / V_i  # slow-roll attractor IC (NO kination!)

    def kg_rhs(N, y):
        phi, dphi = y
        phi_c = np.clip(phi, phi_min + 1e-4, phi_max - 1e-4)
        V, Vp, _, _ = V_funcs(phi_c)
        eps_H = 0.5 * dphi ** 2
        ddphi = -(3.0 - eps_H) * (dphi + Vp / V)
        return [dphi, ddphi]

    def end_event(N, y):
        return 0.5 * y[1] ** 2 - 1.0

    end_event.terminal = True
    end_event.direction = 1.0

    sol = solve_ivp(kg_rhs, [0.0, 180.0], [phi_init, dphi_init],
                    method='RK45', rtol=1e-10, atol=1e-12,
                    events=end_event, max_step=0.1, dense_output=True)
    if not sol.t_events[0].size:
        raise RuntimeError(f"[{label}] Did not reach end of inflation (eps_H=1)!")
    N_end = float(sol.t_events[0][0])

    rows = []
    for N_star in N_targets:
        N_eval = N_end - N_star
        if N_eval < 2.0:
            raise RuntimeError(f"[{label}] Insufficient e-folds ({N_end:.2f}) for N_*={N_star}")
        phi_s, dphi_s = sol.sol(N_eval)
        V, Vp, Vpp, R_s = V_funcs(phi_s)
        Vppp = V_triple_prime(phi_s)

        # Exact slow-roll parameters
        eps_V = 0.5 * (Vp / V) ** 2
        eta_V = Vpp / V
        xi_V2 = (Vp * Vppp) / (V ** 2)
        ns_sr = 1.0 - 6.0 * eps_V + 2.0 * eta_V
        r_sr = 16.0 * eps_V
        alpha_s_sr = 16.0 * eps_V * eta_V - 24.0 * eps_V ** 2 - 2.0 * xi_V2
        As_sr = V / (24.0 * np.pi ** 2 * eps_V)

        # Exact Hubble-flow (full KG) parameters
        eps_1 = 0.5 * dphi_s ** 2
        ddphi_s = kg_rhs(N_eval, [phi_s, dphi_s])[1]
        eps_2 = 2.0 * ddphi_s / dphi_s
        # eps_3 = d ln(eps_2) / dN via tiny symmetric step
        hN = 1e-3
        def get_eps2(Nv):
            pv, dpv = sol.sol(Nv)
            ddpv = kg_rhs(Nv, [pv, dpv])[1]
            return 2.0 * ddpv / dpv
        e2p = get_eps2(N_eval + hN)
        e2m = get_eps2(N_eval - hN)
        eps_3 = (e2p - e2m) / (2.0 * hN * eps_2)

        H2_s = V / (3.0 - eps_1)
        ns_kg = 1.0 - 2.0 * eps_1 - eps_2
        r_kg = 16.0 * eps_1
        alpha_s_kg = -2.0 * eps_1 * eps_2 - eps_2 * eps_3
        As_kg = H2_s / (8.0 * np.pi ** 2 * eps_1)
        z_pactlb = (ns_kg - NS_PACTLB_MEAN) / NS_PACTLB_SIG

        rows.append({
            "model": label,
            "N_star": N_star,
            "N_end_total": float(N_end),
            "phi_star": float(phi_s),
            "R_star_inf": float(R_s),
            "H_star_inf": float(np.sqrt(H2_s)),
            "ns_SR": float(ns_sr),
            "r_SR": float(r_sr),
            "alpha_s_SR": float(alpha_s_sr),
            "As_SR": float(As_sr),
            "ns_KG": float(ns_kg),
            "r_KG": float(r_kg),
            "alpha_s_KG": float(alpha_s_kg),
            "As_KG": float(As_kg),
            "z_PACTLB": float(z_pactlb),
            "in_PACTLB_1sig": bool(abs(z_pactlb) <= 1.0),
        })
    return rows


def main():
    N_ref = 55.0
    alpha_R_cobe = N_ref ** 2 / (288.0 * np.pi ** 2 * A_S_COBE)
    R_star_ref = 3.0 / (12.0 * alpha_R_cobe)  # H^2 ~ M^2/4 => R = 12 H^2 = 3 M^2

    all_rows = []

    # 1. Pure Starobinsky (delta = 0)
    f_star = make_fR_model("power_law", alpha_R_cobe, R_star_ref, delta_const=0.0)
    all_rows += solve_inflation(f_star, (50, 55, 58), label="Starobinsky (delta=0)")

    # 2. Wave 32 phenomenological power-law benchmarks: delta = 0.011, 0.017, 0.024
    # Re-normalize alpha_R_star slightly for exact COBE A_s = 2.10e-9 at N_* = 55
    for d_val in [0.011, 0.017, 0.024]:
        # Quick 2-step multiplicative calibration of alpha_R for exact A_s = 2.10e-9
        a_try = alpha_R_cobe
        for _ in range(3):
            ft = make_fR_model("power_law", a_try, R_star_ref, delta_const=d_val)
            r55 = solve_inflation(ft, (55,), label=f"cal_{d_val}")[0]
            a_try *= r55["As_KG"] / A_S_COBE
        f_w32 = make_fR_model("power_law", a_try, R_star_ref, delta_const=d_val)
        all_rows += solve_inflation(f_w32, (50, 55, 58), label=f"W32_delta={d_val:.3f}")

    # 3. Dynamically generated FRG f(R) models across all 3 scale IDs & chi = 0.1, 1.0, 10.0
    frg_configs = [
        ("FRG k=0.1*R^{1/2}",       0.5,  0.1, 0.0, +1.0, 1.0),
        ("FRG k=1.0*R^{1/2}",       0.5,  1.0, 0.0, +1.0, 1.0),
        ("FRG k=10*R^{1/2}",        0.5, 10.0, 0.0, +1.0, 1.0),
        ("FRG k=1.0*H (xi=0)",      0.5, 1.0/np.sqrt(12.0), 0.0, +1.0, 1.0),
        ("FRG k=1.0*H (xi=1)",      0.5, 1.0/np.sqrt(12.0), 1.0, +1.0, 1.0),
        ("FRG k=1.0*H (alt sign)",  0.5, 1.0/np.sqrt(12.0), 0.0, -1.0, 1.0),
        ("FRG k=R^{1/4} M_P^{1/2}", 0.25, 1.0, 0.0, +1.0, 1.0),
    ]
    for lbl, p_sc, chi, xi, sgn, oeh in frg_configs:
        f_frg = make_fR_model("frg_dynamical", alpha_R_cobe, R_star_ref,
                              p_scale=p_sc, chi=chi, xi=xi, sign_sm=sgn, omega_eh=oeh)
        all_rows += solve_inflation(f_frg, (50, 55, 58), label=lbl)

    # Print dense summary table
    print("=== FULL KLEIN-GORDON + SLOW-ROLL INFLATION TABLE (P-ACT-LB: n_s = 0.9743 +/- 0.0034) ===")
    print(f"{'Model':<26} {'N*':>3} {'n_s(SR)':>9} {'n_s(KG)':>9} {'r(KG)':>9} "
          f"{'alpha_s':>10} {'A_s(KG)':>10} {'z_PACT':>7}")
    for row in all_rows:
        print(f"{row['model']:<26} {row['N_star']:>3} {row['ns_SR']:>9.5f} {row['ns_KG']:>9.5f} "
              f"{row['r_KG']:>9.5f} {row['alpha_s_KG']:>10.2e} {row['As_KG']:>10.3e} "
              f"{row['z_PACTLB']:>+7.2f}")

    # Exact shift diagnostics vs Starobinsky at N_* = 55
    star55 = next(r for r in all_rows if r["model"].startswith("Starobinsky") and r["N_star"] == 55)
    print("\n=== EXACT FRG - STAROBINSKY SHIFTS AT N_* = 55 ===")
    for row in all_rows:
        if row["model"].startswith("FRG") and row["N_star"] == 55:
            dns = row["ns_SR"] - star55["ns_SR"]
            dr = row["r_SR"] - star55["r_SR"]
            print(f"  {row['model']:<26}: dn_s = {dns:+.3e}, dr = {dr:+.3e}")

    # Save CSV and JSON
    with open("inflation_observables.json", "w") as f:
        json.dump(all_rows, f, indent=2)
    with open("inflation_observables.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("\nSaved inflation_observables.json and inflation_observables.csv")


if __name__ == "__main__":
    main()
