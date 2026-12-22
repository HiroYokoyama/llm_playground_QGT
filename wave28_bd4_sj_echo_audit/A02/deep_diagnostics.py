import json
import math
import numpy as np
from scipy.integrate import solve_ivp

SQRT_8PI = math.sqrt(8.0 * math.pi)
M_SUN_KG = 1.98841e30
M_PL_KG  = 2.176434e-8
M_SUN_IN_MPL = M_SUN_KG / M_PL_KG
BETA = math.sqrt(2.0 / 3.0)

with open("w28_a2_results.json") as f:
    data = json.load(f)

print("=== 1. Inspecting 10 M_sun & 30 M_sun from w28_a2_results.json ===")
for r in data["anomaly_interior_runs"]:
    if r["mass_label"] in ("10_M_sun", "30_M_sun") and r["alpha_label"] == "alpha_R2_5.068e8":
        print(f"\n{r['mass_label']} | {r['anomaly']}:")
        for k in ["r_h_ellP", "r_mod_1pct_ellP", "r_mod_O1_ellP", "r_K_alpha_ellP",
                  "r_ad_break_ellP", "zoom_R_scale_ellP", "zoom_mu_local", "zoom_A_local",
                  "phi_min", "phi_max", "alpha_R_J_max", "dphi_sign_changes", "r_ode_1pct_ellP", "outcome"]:
            print(f"  {k:22s}: {r.get(k)}")

print("\n=== 2. Re-integrating 10 M_sun (SM & Scalar) with exact high-res sampling ===")
alpha = 5.068e8
m_s = 1.0 / math.sqrt(6.0 * alpha)
for m_label, M_mpl in [("10_M_sun", 10.0 * M_SUN_IN_MPL), ("30_M_sun", 30.0 * M_SUN_IN_MPL)]:
    r_h_MP = 2.0 * M_mpl / SQRT_8PI
    for anom_name, c_anom in [("SM", -2.5770e-3), ("Scalar", 3.5181e-5)]:
        coeff_2aR = 2.0 * alpha * 12.0 * abs(c_anom) * (r_h_MP**2)
        r_mod_1pct = (coeff_2aR / 0.01)**(1.0 / 6.0)
        r_mod_O1   = (coeff_2aR / 1.0)**(1.0 / 6.0)
        r_ad_break = (6.0 * alpha * r_h_MP)**(1.0 / 3.0)

        # Start RIGHT at R_s = 5 * r_mod_O1 (where 2*alpha*|R_J| = 5^-6 = 6.4e-5)
        # No! Start at R_s = 3 * r_mod_1pct so we see the transition cleanly from 0.001% to >100%!
        R_s = 3.0 * r_mod_1pct
        T_s = math.sqrt(R_s**3 / r_h_MP)
        mu_l = m_s * T_s
        eps_geom = R_s / r_h_MP
        A_l = 12.0 * c_anom * r_h_MP / (R_s**3)

        # Initial adiabatic phi at z0 = 1.0
        phi0 = -math.sqrt(6.0) * (alpha * 12.0 * c_anom * r_h_MP**2) / (R_s**6)
        dphi0 = (-6.0 * phi0 / 1.0) * (-1.0)

        def rhs(w, y):
            z, ha, hr, phi, dphi = y
            if z <= 1e-4 or not math.isfinite(z) or not math.isfinite(phi):
                return [0.0, 0.0, 0.0, 0.0, 0.0]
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
        zs = sol.y[0]
        phis = sol.y[3]
        dphis = sol.y[4]
        bps = np.clip(BETA * phis, -80.0, 80.0)
        z_Js = zs * np.exp(-0.5 * bps)
        two_alpha_R = np.exp(bps) - 1.0
        dzJ = np.diff(z_Js)
        bounced = bool(np.any(dzJ > 0))
        idx_1 = np.where(np.abs(two_alpha_R) >= 0.01)[0]
        idx_O1 = np.where(np.abs(two_alpha_R) >= 1.0)[0]
        r_1_str = f"{zs[idx_1[0]] * R_s * SQRT_8PI:.3e} ell_P" if len(idx_1) else "None"
        r_O1_str = f"{zs[idx_O1[0]] * R_s * SQRT_8PI:.3e} ell_P" if len(idx_O1) else "None"
        # Check effective equation of state / metric behavior near final point
        hr_f, ha_f = sol.y[2, -1], sol.y[1, -1]
        print(f"\n  [{m_label} | {anom_name}] R_s={R_s*SQRT_8PI:.3e} ell_P, mu_local={mu_l:.3e}, A_local={A_l:.3e}, phi0={phi0:+.3e}")
        print(f"    status={sol.status}, events={[len(e) for e in sol.t_events]}, nfev={sol.nfev}")
        print(f"    z_end={zs[-1]:.3e} (r={zs[-1]*R_s*SQRT_8PI:.3e} ell_P), z_J_end={z_Js[-1]:.3e}, bounced={bounced}")
        print(f"    phi=[{phis.min():+.3e}, {phis.max():+.3e}], phi_end={phis[-1]:+.3e}, |2aR|_max={np.max(np.abs(two_alpha_R)):.3e}")
        print(f"    r_mod(an,1%)={r_mod_1pct*SQRT_8PI:.3e} ell_P | r_mod(ode,1%)={r_1_str}")
        print(f"    r_mod(an,O1)={r_mod_O1*SQRT_8PI:.3e} ell_P | r_mod(ode,O1)={r_O1_str}")
        print(f"    final ha/hr = {ha_f/hr_f:.4f} (Schwarzschild=-0.5000, deSitter=+1.0000, Kasner p_a/p_r)")
        print(f"    dphi^2 / 2V at end: {(0.5*dphis[-1]**2)/(max(0.75*mu_l**2*(1-math.exp(-max(min(BETA*phis[-1],80),-80)))**2, 1e-300)):.3e}")

print("\n=== 3. Checking whether the 'Jordan bounce' is a conformal-factor artifact ===")
for m_label, M_mpl in [("1e6_M_P", 1e6)]:
    r_h_MP = 2.0 * M_mpl / SQRT_8PI
    mu = m_s * r_h_MP
    phi0, dphi0 = 0.5, 0.0
    x0 = 0.999
    s0 = math.sqrt(1.0 / x0 - 1.0)
    def rhs_vac(u, y):
        X, ha, hr, phi, dphi = y
        if X <= 1e-4: return [0.0]*5
        bp = max(min(BETA * phi, 80.0), -80.0)
        em = math.exp(-bp)
        V = 0.75 * mu**2 * (1.0 - em)**2
        Vp = math.sqrt(1.5) * mu**2 * (1.0 - em) * em
        dX = X * hr
        dhr = -1.5 * hr**2 - 0.5 / (X**2) - 0.5 * (0.5 * dphi**2 - V)
        dha = -dhr - ha**2 - hr**2 - ha * hr - (0.5 * dphi**2 - V)
        ddphi = -(ha + 2.0 * hr) * dphi - Vp
        return [dX, dha, dhr, dphi, ddphi]
    def ev_x(u, y): return y[0] - 1e-4
    ev_x.terminal = True; ev_x.direction = -1
    sol = solve_ivp(rhs_vac, [0.0, 2.0], [x0, 1/(2*x0**2*s0), -s0/x0, phi0, dphi0],
                    method="DOP853", rtol=1e-10, atol=1e-12, events=[ev_x])
    Xs = sol.y[0]
    hrs = sol.y[2]
    phis = sol.y[3]
    X_Js = Xs * np.exp(-0.5 * BETA * phis)
    print(f"  1e6_M_P phi0=+0.5: Einstein X_min={Xs.min():.3e}, Einstein dX/du ever > 0? {bool(np.any(hrs > 0))}")
    print(f"    Jordan X_J start={X_Js[0]:.4f}, max={X_Js.max():.4f}, end={X_Js[-1]:.4f}, u_end={sol.t[-1]:.4f}")
    print(f"    status={sol.status}, phi_start={phis[0]:+.4f}, phi_min={phis.min():+.4f}, phi_end={phis[-1]:+.4f}")
