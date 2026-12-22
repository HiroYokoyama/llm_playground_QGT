import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

SQRT_8PI = math.sqrt(8.0 * math.pi)
M_SUN_KG = 1.98841e30
M_PL_KG  = 2.176434e-8
M_SUN_IN_MPL = M_SUN_KG / M_PL_KG
BETA = math.sqrt(2.0 / 3.0)

ALPHA_LIST = {
    "alpha_R2_5.068e8": 5.068e8,
    "alpha_R_9.86e8":   9.86e8,
}
ANOMALIES = {
    "SM":     (283.0/120.0 - 995.5/360.0) / (16.0 * math.pi**2),
    "Scalar": (1.0/120.0 - 1.0/360.0) / (16.0 * math.pi**2),
}

rows = []
print("=== Exact Zoomed Astrophysical BH Integration (10 M_sun, 30 M_sun) ===")
for a_label, alpha in ALPHA_LIST.items():
    m_s = 1.0 / math.sqrt(6.0 * alpha)
    for m_label, M_mpl in [("10_M_sun", 10.0 * M_SUN_IN_MPL), ("30_M_sun", 30.0 * M_SUN_IN_MPL)]:
        r_h_MP = 2.0 * M_mpl / SQRT_8PI
        r_h_ellP = 2.0 * M_mpl
        for anom_name, c_anom in ANOMALIES.items():
            coeff_2aR = 2.0 * alpha * 12.0 * abs(c_anom) * (r_h_MP**2)
            r_mod_1pct = (coeff_2aR / 0.01)**(1.0 / 6.0)
            r_mod_O1   = (coeff_2aR / 1.0)**(1.0 / 6.0)
            r_ad_break = (6.0 * alpha * r_h_MP)**(1.0 / 3.0)

            R_s = 3.0 * r_mod_1pct
            T_s = math.sqrt(R_s**3 / r_h_MP)
            mu_l = m_s * T_s
            eps_geom = R_s / r_h_MP
            A_l = 12.0 * c_anom * r_h_MP / (R_s**3)
            phi0 = -math.sqrt(6.0) * (alpha * 12.0 * c_anom * r_h_MP**2) / (R_s**6)
            dphi0 = (-6.0 * phi0 / 1.0) * (-1.0)

            def rhs(w, y):
                z, ha, hr, phi, dphi = y
                if z <= 1e-4 or not math.isfinite(z) or not math.isfinite(phi):
                    return [0.0]*5
                bp = max(min(BETA * phi, 80.0), -80.0)
                em = math.exp(-bp)
                V = 0.75 * mu_l**2 * (1.0 - em)**2
                Vp = math.sqrt(1.5) * mu_l**2 * (1.0 - em) * em
                src_phi = -(1.0 / math.sqrt(6.0)) * math.exp(bp) * (A_l / (z**6))
                dz = z * hr
                dhr = -1.5 * hr**2 - 0.5 * eps_geom / (z**2) - 0.5 * (0.5 * dphi**2 - V)
                dha = -dhr - ha**2 - hr**2 - ha * hr - (0.5 * dphi**2 - V)
                ddphi = -(ha + 2.0 * hr) * dphi - Vp + src_phi
                return [dz, dha, dhr, dphi, ddphi]

            def ev_z(w, y): return y[0] - 1e-3
            ev_z.terminal = True; ev_z.direction = -1
            def ev_fR(w, y): return y[3] + 10.0
            ev_fR.terminal = True; ev_fR.direction = -1
            def ev_phi(w, y): return 20.0 - abs(y[3])
            ev_phi.terminal = True

            sol = solve_ivp(rhs, [0.0, 2.0], [1.0, 0.5, -1.0, phi0, dphi0],
                            method="Radau", rtol=1e-10, atol=1e-13,
                            events=[ev_z, ev_fR, ev_phi])
            zs, has, hrs, phis, dphis = sol.y
            bps = np.clip(BETA * phis, -80.0, 80.0)
            two_aR = np.exp(bps) - 1.0
            idx_1 = np.where(np.abs(two_aR) >= 0.01)[0]
            idx_O1 = np.where(np.abs(two_aR) >= 1.0)[0]
            r_1_ellP = float(zs[idx_1[0]] * R_s * SQRT_8PI) if len(idx_1) else None
            r_O1_ellP = float(zs[idx_O1[0]] * R_s * SQRT_8PI) if len(idx_O1) else None
            em_end = math.exp(-max(min(BETA * phis[-1], 80.0), -80.0))
            V_end = max(0.75 * mu_l**2 * (1.0 - em_end)**2, 1e-300)
            ke_over_V = float(0.5 * dphis[-1]**2 / V_end)
            row = {
                "alpha_label": a_label,
                "mass_label": m_label,
                "anomaly": anom_name,
                "r_h_ellP": r_h_ellP,
                "r_ad_break_ellP": r_ad_break * SQRT_8PI,
                "r_mod_ad_1pct_ellP": r_mod_1pct * SQRT_8PI,
                "r_mod_ode_1pct_ellP": r_1_ellP,
                "r_mod_ode_O1_ellP": r_O1_ellP,
                "r_mod_ode_over_rh": (r_1_ellP / r_h_ellP) if r_1_ellP else None,
                "ratio_ad_to_ode": (r_mod_1pct * SQRT_8PI / r_1_ellP) if r_1_ellP else None,
                "ratio_ode_to_BR_core": (r_1_ellP / 2.374) if r_1_ellP else None,
                "phi_end": float(phis[-1]),
                "ha_over_hr_end": float(has[-1] / hrs[-1]),
                "KE_over_V_end": ke_over_V,
                "two_aR_max": float(np.max(np.abs(two_aR))),
                "mu_local": mu_l,
            }
            rows.append(row)
            rO1_s = f"{r_O1_ellP:.3e}" if r_O1_ellP else "None"
            print(
                f"  {a_label} | {m_label:8s} | {anom_name:6s} | r_ad_br={r_ad_break*SQRT_8PI:.3e} | "
                f"r_mod(ad)={r_mod_1pct*SQRT_8PI:.3e} | r_mod(ode,1%)={r_1_ellP:.3e} ({row['ratio_ad_to_ode']:.1f}x smaller) | "
                f"r_mod(ode,O1)={rO1_s:>9s} | ha/hr={row['ha_over_hr_end']:+.4f} | KE/V={ke_over_V:.2e}"
            )

with open("w28_a2_astro_exact.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print("\nSaved w28_a2_astro_exact.csv")
