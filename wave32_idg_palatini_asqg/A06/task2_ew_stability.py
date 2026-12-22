import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Physical constants (PDG)
M_P_REDUCED = 2.435e18   # GeV
M_PL = 1.2209e19         # GeV (1/sqrt(G_N))
M_T_REF = 172.69         # GeV (PDG central)
M_H_OBS = 125.25         # GeV (PDG central)
M_H_ERR = 0.17           # GeV
ALPHA_S_REF = 0.1179     # PDG central

# ==============================================================================
# Buttazzo et al. (2013, arXiv:1307.3536) MSbar boundary conditions at mu = M_t
# ==============================================================================
def sm_bc_at_Mt(M_H=M_H_OBS, M_t=M_T_REF, alpha_s=ALPHA_S_REF):
    dg3 = 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (M_t - 173.10)
    g3 = 1.1666 + dg3
    g2 = 0.64822 + 0.00004 * (M_t - 173.10)
    gp = 0.35761 + 0.00011 * (M_t - 173.10)  # SM U(1)_Y coupling g' (not GUT-norm)
    yt = 0.93558 + 0.00550 * (M_t - 173.10) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam = 0.12711 + 0.00206 * (M_H - 125.66) - 0.00004 * (M_t - 173.10)
    return np.array([gp, g2, g3, yt, lam])

# ==============================================================================
# 2-Loop Standard Model RGEs (Buttazzo et al. 2013, Appendix A)
# Convention: V_H = lambda_H * (H^dagger H)^2 (matches lam(M_t) ~ 0.127)
# ==============================================================================
def g_N_running(mu, g_star=0.70732, M_tr=M_P_REDUCED):
    # Smooth FRG interpolation: g_N(k) = (k^2 / M_tr^2) / (1 + k^2 / (g_star * M_tr^2))
    # Matches g_N(k) ~ G_N(0) k^2 in IR and saturates at g_star in UV.
    x = (mu / M_tr)**2
    return x / (1.0 + x / g_star)

def sm_2loop_rhs(t, y, f_lam=0.0, f_y=0.0, g_star=0.70732, use_grav=False):
    gp, g2, g3, yt, lam = y
    mu = M_T_REF * np.exp(t)

    # 1-loop factor
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1 * k1

    gp2, gp4 = gp**2, gp**4
    g22, g24 = g2**2, g2**4
    g32, g34 = g3**2, g3**4
    yt2, yt4 = yt**2, yt**4
    lam2, lam3 = lam**2, lam**3

    # 1-loop beta functions
    bgp1 = (41.0 / 6.0) * gp**3
    bg21 = -(19.0 / 6.0) * g2**3
    bg31 = -7.0 * g3**3

    byt1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
    blam1 = (
        24.0 * lam2
        + 12.0 * lam * yt2
        - 6.0 * yt4
        - 3.0 * lam * (3.0 * g22 + gp2)
        + (3.0 / 8.0) * (2.0 * g24 + (g22 + gp2)**2)
    )

    # 2-loop beta functions (Buttazzo et al. 2013 Eq. A.1-A.5)
    bgp2 = gp**3 * ((199.0 / 18.0) * gp2 + 4.5 * g22 + (44.0 / 3.0) * g32 - (17.0 / 6.0) * yt2)
    bg22 = g2**3 * (1.5 * gp2 + (35.0 / 6.0) * g22 + 12.0 * g32 - 1.5 * yt2)
    bg32 = g3**3 * ((11.0 / 6.0) * gp2 + 4.5 * g22 - 26.0 * g32 - 2.0 * yt2)

    byt2 = yt * (
        -12.0 * yt4
        + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32 - 12.0 * lam)
        + 6.0 * lam2
        + (1187.0 / 216.0) * gp4
        - (3.0 / 4.0) * gp2 * g22
        + (19.0 / 9.0) * gp2 * g32
        - (23.0 / 4.0) * g24
        + 9.0 * g22 * g32
        - 108.0 * g34
    )

    blam2 = (
        -312.0 * lam3
        - 144.0 * lam2 * yt2
        + 36.0 * lam2 * (3.0 * g22 + gp2)
        - 3.0 * lam * yt4
        + lam * yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g22 + 80.0 * g32)
        - (73.0 / 8.0) * lam * g24
        + (39.0 / 4.0) * lam * g22 * gp2
        + (629.0 / 24.0) * lam * gp4
        + 30.0 * yt**6
        - yt4 * ((8.0 / 3.0) * gp2 + 32.0 * g32)
        - yt2 * ((19.0 / 4.0) * gp4 - (21.0 / 2.0) * gp2 * g22 + (9.0 / 4.0) * g24)
        + (305.0 / 16.0) * g2**6
        - (289.0 / 48.0) * g24 * gp2
        - (559.0 / 48.0) * g22 * gp4
        - (379.0 / 48.0) * gp**6
    )

    dgp = k1 * bgp1 + k2 * bgp2
    dg2 = k1 * bg21 + k2 * bg22
    dg3 = k1 * bg31 + k2 * bg32
    dyt = k1 * byt1 + k2 * byt2
    dlam = k1 * blam1 + k2 * blam2

    if use_grav:
        gn = g_N_running(mu, g_star=g_star, M_tr=M_P_REDUCED)
        dlam += f_lam * gn * lam
        if f_y != 0.0:
            dyt += f_y * gn * yt

    return np.array([dgp, dg2, dg3, dyt, dlam])

def integrate_sm(M_H=M_H_OBS, M_t=M_T_REF, alpha_s=ALPHA_S_REF,
                 mu_max=M_P_REDUCED, f_lam=0.0, f_y=0.0, g_star=0.70732, use_grav=False):
    y0 = sm_bc_at_Mt(M_H=M_H, M_t=M_t, alpha_s=alpha_s)
    t_max = np.log(mu_max / M_T_REF)
    sol = solve_ivp(
        lambda t, y: sm_2loop_rhs(t, y, f_lam=f_lam, f_y=f_y, g_star=g_star, use_grav=use_grav),
        (0.0, t_max), y0, method='RK45', rtol=1e-10, atol=1e-12, max_step=0.1
    )
    return sol

def find_instability_scale(sol):
    lam = sol.y[4]
    t = sol.t
    for i in range(len(lam) - 1):
        if lam[i] >= 0.0 and lam[i + 1] < 0.0:
            # linear interpolation
            frac = lam[i] / (lam[i] - lam[i + 1])
            t_inst = t[i] + frac * (t[i + 1] - t[i])
            return M_T_REF * np.exp(t_inst)
    return None

def main():
    # 1. Pure SM baseline (no gravity)
    sol_sm = integrate_sm(M_H=M_H_OBS, M_t=M_T_REF, alpha_s=ALPHA_S_REF, mu_max=M_P_REDUCED, use_grav=False)
    mu_I = find_instability_scale(sol_sm)
    lam_MP_sm = float(sol_sm.y[4, -1])
    beta_MP_sm = float(sm_2loop_rhs(sol_sm.t[-1], sol_sm.y[:, -1], use_grav=False)[4])

    # Find M_H giving lambda_H(M_P) = 0 in pure SM
    def lam_at_MP(mH, mT=M_T_REF, aS=ALPHA_S_REF):
        s = integrate_sm(M_H=mH, M_t=mT, alpha_s=aS, mu_max=M_P_REDUCED, use_grav=False)
        return float(s.y[4, -1])

    mH_crit_central = brentq(lam_at_MP, 120.0, 138.0)
    mH_crit_mT_lo = brentq(lambda mH: lam_at_MP(mH, mT=M_T_REF - 0.30), 120.0, 138.0)
    mH_crit_mT_hi = brentq(lambda mH: lam_at_MP(mH, mT=M_T_REF + 0.30), 120.0, 138.0)
    mH_crit_aS_lo = brentq(lambda mH: lam_at_MP(mH, aS=ALPHA_S_REF - 0.0009), 120.0, 138.0)
    mH_crit_aS_hi = brentq(lambda mH: lam_at_MP(mH, aS=ALPHA_S_REF + 0.0009), 120.0, 138.0)

    # 2. Scan f_lambda in [0.01, 5.0] with ASQG gravitational term (g* = 0.70732 pure grav, and g* = 3.21724 SM Litim)
    f_lam_vals = np.unique(np.concatenate([
        np.geomspace(0.01, 5.0, 20),
        np.array([0.1, 0.5, 1.0, 2.0, 3.0, 5.0])
    ]))
    mu_UV = 1.0e21  # GeV (above M_P)

    scan_rows = []
    for g_label, g_star in [("litim_pure_grav", 0.70732), ("litim_SM", 3.21724)]:
        for f_lam in f_lam_vals:
            sol_g = integrate_sm(M_H=M_H_OBS, M_t=M_T_REF, alpha_s=ALPHA_S_REF,
                                 mu_max=mu_UV, f_lam=float(f_lam), g_star=g_star, use_grav=True)
            # Value at M_P and at mu_UV
            idx_MP = int(np.argmin(np.abs(sol_g.t - np.log(M_P_REDUCED / M_T_REF))))
            lam_MP = float(sol_g.y[4, idx_MP])
            lam_UV = float(sol_g.y[4, -1])

            # Solve for M_H^{SW}(f_lam) such that lambda_H(mu_UV) = 0 (UV boundary condition lambda_H -> 0)
            def lam_UV_fn(mH):
                s = integrate_sm(M_H=mH, M_t=M_T_REF, alpha_s=ALPHA_S_REF,
                                 mu_max=mu_UV, f_lam=float(f_lam), g_star=g_star, use_grav=True)
                return float(s.y[4, -1])
            try:
                mH_sw = brentq(lam_UV_fn, 120.0, 140.0)
            except ValueError:
                mH_sw = None

            scan_rows.append({
                "g_star_label": g_label,
                "g_star": g_star,
                "f_lambda": float(f_lam),
                "lambda_H_at_MP_obs_MH": lam_MP,
                "lambda_H_at_1e21_obs_MH": lam_UV,
                "M_H_SW_GeV": float(mH_sw) if mH_sw is not None else None,
                "delta_MH_sigma": float((mH_sw - M_H_OBS) / M_H_ERR) if mH_sw is not None else None,
            })

    # 3. Also test M_H_SW sensitivity to M_t for f_lambda = 1.0
    sw_sensitivity = []
    for mT in [171.7, 172.0, 172.39, 172.69, 172.99, 173.3, 173.7]:
        def fn_mT(mH):
            s = integrate_sm(M_H=mH, M_t=mT, alpha_s=ALPHA_S_REF,
                             mu_max=mu_UV, f_lam=1.0, g_star=0.70732, use_grav=True)
            return float(s.y[4, -1])
        mH_sw = float(brentq(fn_mT, 120.0, 140.0))
        sw_sensitivity.append({
            "M_t_GeV": mT,
            "M_H_SW_GeV": mH_sw,
            "delta_MH_GeV": mH_sw - M_H_OBS,
            "delta_MH_sigma": (mH_sw - M_H_OBS) / M_H_ERR,
        })

    output = {
        "inputs": {
            "M_H_obs_GeV": M_H_OBS,
            "M_H_err_GeV": M_H_ERR,
            "M_t_ref_GeV": M_T_REF,
            "alpha_s_MZ": ALPHA_S_REF,
            "M_P_reduced_GeV": M_P_REDUCED,
            "mu_UV_GeV": mu_UV,
        },
        "pure_SM_baseline": {
            "instability_scale_GeV": float(mu_I) if mu_I else None,
            "log10_mu_I_GeV": float(np.log10(mu_I)) if mu_I else None,
            "lambda_H_at_MP": lam_MP_sm,
            "beta_lambda_at_MP": beta_MP_sm,
            "M_H_crit_GeV": float(mH_crit_central),
            "M_H_crit_mT_minus_1sigma": float(mH_crit_mT_lo),
            "M_H_crit_mT_plus_1sigma": float(mH_crit_mT_hi),
            "M_H_crit_aS_minus_1sigma": float(mH_crit_aS_lo),
            "M_H_crit_aS_plus_1sigma": float(mH_crit_aS_hi),
        },
        "f_lambda_scan": scan_rows,
        "M_t_sensitivity_at_flam_1": sw_sensitivity,
    }

    with open("task2_results.json", "w") as f:
        json.dump(output, f, indent=2)

    with open("task2_f_lambda_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["g_star_label", "g_star", "f_lambda", "lambda_H_MP_obsMH", "lambda_H_1e21_obsMH", "M_H_SW_GeV", "delta_MH_sigma"])
        for row in scan_rows:
            w.writerow([
                row["g_star_label"], row["g_star"], f"{row['f_lambda']:.4f}",
                f"{row['lambda_H_at_MP_obs_MH']:.6f}", f"{row['lambda_H_at_1e21_obs_MH']:.6f}",
                f"{row['M_H_SW_GeV']:.4f}" if row["M_H_SW_GeV"] is not None else "",
                f"{row['delta_MH_sigma']:.2f}" if row["delta_MH_sigma"] is not None else "",
            ])

    print("=== PURE SM 2-LOOP BASELINE ===")
    print(f"Instability scale mu_I: {mu_I:.3e} GeV (log10 = {np.log10(mu_I):.2f})")
    print(f"lambda_H(M_P) at M_H={M_H_OBS}: {lam_MP_sm:.6f}, beta_lam(M_P)={beta_MP_sm:.6e}")
    print(f"M_H_crit (lam(M_P)=0): {mH_crit_central:.3f} GeV (delta vs obs = {(mH_crit_central-M_H_OBS)/M_H_ERR:+.2f} sigma)")
    print(f"  M_t +/- 0.30 GeV => M_H_crit in [{mH_crit_mT_lo:.3f}, {mH_crit_mT_hi:.3f}] GeV")
    print(f"  alpha_s +/- 0.0009 => M_H_crit in [{mH_crit_aS_hi:.3f}, {mH_crit_aS_lo:.3f}] GeV")

    print("\n=== REPRESENTATIVE f_lambda SCAN (g*=0.70732, pure grav Litim) ===")
    for row in scan_rows:
        if row["g_star_label"] == "litim_pure_grav" and row["f_lambda"] in [0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0]:
            print(f"  f_lam={row['f_lambda']:5.2f} | lam(M_P)={row['lambda_H_at_MP_obs_MH']:+.5f} | lam(1e21)={row['lambda_H_at_1e21_obs_MH']:+.4e} | M_H_SW={row['M_H_SW_GeV']:.3f} GeV ({row['delta_MH_sigma']:+.1f} sigma)")

    print("\n=== M_t SENSITIVITY (f_lambda=1.0, g*=0.70732) ===")
    for s in sw_sensitivity:
        print(f"  M_t={s['M_t_GeV']:.2f} GeV => M_H_SW={s['M_H_SW_GeV']:.3f} GeV ({s['delta_MH_sigma']:+.1f} sigma)")

if __name__ == "__main__":
    main()
