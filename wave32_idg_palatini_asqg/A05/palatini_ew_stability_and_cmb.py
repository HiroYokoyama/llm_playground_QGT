import json
import numpy as np
from scipy.integrate import solve_ivp

M_P_GEV = 2.435e18
M_Z_GEV = 91.1876
M_H_GEV = 125.25
ALPHA_S_MZ = 0.1180

# Standard Buttazzo et al. (2013) [arXiv:1307.3536] NNLO MS-bar matching at mu = M_t = 173.1 GeV
# with linear sensitivity coefficients in (M_t - 173.1), (M_h - 125.1), (alpha_s - 0.1184)
def sm_initial_couplings(M_t, M_h=M_H_GEV, alpha_s=ALPHA_S_MZ):
    dMt = M_t - 173.10
    dMh = M_h - 125.10
    das = alpha_s - 0.1184
    g1 = 0.35830 + 0.00011 * dMt - 0.00020 * (M_t - 173.10) * 0.0  # GUT-normalized g' = sqrt(3/5) g1; here g1 = g' (hypercharge)
    # Wait: Buttazzo et al. Eq. (A.1) uses g' (NOT sqrt(5/3)-normalized), g, g_s, y_t, lambda at mu = M_t:
    gp = 0.35830 + 0.00011 * dMt - 0.00020 * 0.0  # MW shift neglected
    g2 = 0.64779 + 0.00004 * dMt + 0.00011 * 0.0
    g3 = 1.1666 + 0.00314 * (das / 0.0007) - 0.00046 * dMt
    yt = 0.93690 + 0.00556 * dMt - 0.00042 * (das / 0.0007)
    lam = 0.12604 + 0.00206 * dMh - 0.00004 * dMt
    return np.array([gp, g2, g3, yt, lam])

def sm_2loop_betas(t, y):
    """2-loop Standard Model RGEs in MS-bar, t = ln(mu / GeV).
    Couplings: y = [g', g, g_s, y_t, lam].
    Sources: Machacek-Vaughn / Buttazzo et al. (2013) Appendix A (g' = g_Y hypercharge).
    """
    gp, g, gs, yt, lam = y
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1**2

    gp2, g2, gs2, yt2, lam2 = gp**2, g**2, gs**2, yt**2, lam**2
    gp4, g4, gs4, yt4 = gp2**2, g2**2, gs2**2, yt2**2

    # 1-loop beta functions (mu d/dmu)
    b1_gp = (41.0 / 6.0) * gp**3
    b1_g  = -(19.0 / 6.0) * g**3
    b1_gs = -7.0 * gs**3
    b1_yt = yt * ((9.0 / 2.0) * yt2 - (17.0 / 12.0) * gp2 - (9.0 / 4.0) * g2 - 8.0 * gs2)
    b1_lam = (24.0 * lam2 - 3.0 * lam * (3.0 * g2 + gp2 - 4.0 * yt2)
              + (3.0 / 8.0) * (2.0 * g4 + (g2 + gp2)**2) - 6.0 * yt4)

    # 2-loop beta functions
    b2_gp = gp**3 * ((199.0 / 18.0) * gp2 + (9.0 / 2.0) * g2 + (44.0 / 3.0) * gs2 - (17.0 / 6.0) * yt2)
    b2_g  = g**3 * ((3.0 / 2.0) * gp2 + (35.0 / 6.0) * g2 + 12.0 * gs2 - (3.0 / 2.0) * yt2)
    b2_gs = gs**3 * ((11.0 / 6.0) * gp2 + (9.0 / 2.0) * g2 - 26.0 * gs2 - 2.0 * yt2)
    b2_yt = yt * (-12.0 * yt4 + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g2 + 36.0 * gs2 - 12.0 * lam)
                  + 6.0 * lam2 - (108.0) * gs4 - (23.0 / 4.0) * g4 + (1187.0 / 216.0) * gp4
                  + 9.0 * g2 * gs2 + (19.0 / 9.0) * gp2 * gs2 - (3.0 / 4.0) * gp2 * g2)
    b2_lam = (-312.0 * lam**3 + 36.0 * lam2 * (gp2 + 3.0 * g2) - 144.0 * lam2 * yt2
              - lam * (3.0 * yt4 - yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g2 + 80.0 * gs2)
                       - (629.0 / 24.0) * gp4 - (39.0 / 4.0) * gp2 * g2 + (73.0 / 8.0) * g4)
              + 30.0 * yt**6 - 32.0 * gs2 * yt4 - (8.0 / 3.0) * gp2 * yt4
              - (9.0 / 4.0) * g4 * yt2 + (21.0 / 2.0) * gp2 * g2 * yt2 - (19.0 / 4.0) * gp4 * yt2
              + (305.0 / 16.0) * g**6 - (289.0 / 48.0) * g4 * gp2
              - (559.0 / 48.0) * g2 * gp4 - (379.0 / 48.0) * gp**6)

    return np.array([
        k1 * b1_gp + k2 * b2_gp,
        k1 * b1_g  + k2 * b2_g,
        k1 * b1_gs + k2 * b2_gs,
        k1 * b1_yt + k2 * b2_yt,
        k1 * b1_lam + k2 * b2_lam,
    ])

def run_sm_rge(M_t, mu_thr=None, dlam_thr=0.0):
    y0 = sm_initial_couplings(M_t)
    t0 = np.log(M_t)
    t_end = np.log(M_P_GEV)

    if mu_thr is not None and M_t < mu_thr < M_P_GEV and dlam_thr != 0.0:
        t_thr = np.log(mu_thr)
        sol1 = solve_ivp(sm_2loop_betas, [t0, t_thr], y0, rtol=1e-9, atol=1e-12)
        y_thr = sol1.y[:, -1].copy()
        y_thr[4] += dlam_thr
        sol2 = solve_ivp(sm_2loop_betas, [t_thr, t_end], y_thr, rtol=1e-9, atol=1e-12)
        ts = np.concatenate([sol1.t, sol2.t])
        lams = np.concatenate([sol1.y[4], sol2.y[4]])
    else:
        sol = solve_ivp(sm_2loop_betas, [t0, t_end], y0, rtol=1e-9, atol=1e-12, max_step=0.1)
        ts = sol.t
        lams = sol.y[4]

    # Find instability scale (first zero crossing from positive to negative)
    mu_inst = None
    neg_idx = np.where(lams < 0.0)[0]
    if len(neg_idx) > 0:
        i = neg_idx[0]
        if i > 0:
            # linear interpolation in t
            t_cross = ts[i-1] + (0.0 - lams[i-1]) * (ts[i] - ts[i-1]) / (lams[i] - lams[i-1])
            mu_inst = float(np.exp(t_cross))
        else:
            mu_inst = float(np.exp(ts[0]))

    lam_min = float(np.min(lams))
    mu_min = float(np.exp(ts[int(np.argmin(lams))]))
    lam_MP = float(lams[-1])
    # Evaluate lambda at representative Palatini inflation scale mu_inf ~ 5e13 GeV
    idx_inf = int(np.argmin(np.abs(ts - np.log(5e13))))
    lam_inf = float(lams[idx_inf])
    # And at metric inflation scale mu_met ~ 1e16 GeV
    idx_met = int(np.argmin(np.abs(ts - np.log(1e16))))
    lam_met = float(lams[idx_met])
    return {
        "M_t_GeV": M_t,
        "dlam_thr": dlam_thr,
        "lam_min": lam_min,
        "mu_min_GeV": mu_min,
        "mu_inst_GeV": mu_inst,
        "lam_at_5e13": lam_inf,
        "lam_at_1e16": lam_met,
        "lam_at_MP": lam_MP,
        "stable_to_MP": bool(lam_min >= 0.0),
        "stable_to_5e13": bool(mu_inst is None or mu_inst > 5e13),
    }

# Scan M_t in [171.0, 173.5] GeV (no threshold jump)
mt_grid = np.linspace(171.0, 173.5, 11)
ew_no_thr = [run_sm_rge(float(mt)) for mt in mt_grid]

# Threshold jump scan at benchmark M_t = 172.5 GeV, mu_thr = Lambda_UV^Pal = M_P/sqrt(1e8) = 2.435e14 GeV
mu_thr_pal = M_P_GEV / np.sqrt(1e8)
dlam_grid = [-0.01, -0.005, 0.0, 0.005, 0.01, 0.02]
ew_thr = [run_sm_rge(172.5, mu_thr=mu_thr_pal, dlam_thr=dl) for dl in dlam_grid]

# ---- CMB Distinguishability: Palatini vs Starobinsky vs alpha-attractors ----
# LiteBIRD: sigma_r ~ 1.0e-3, sigma_ns ~ 4.0e-3 (combined w/ Planck)
# LiteBIRD + CMB-S4: sigma_r ~ 5.0e-4, sigma_ns ~ 2.0e-3 (conservative forecast)
SIG_R_LB, SIG_NS_LB = 1.0e-3, 4.0e-3
SIG_R_S4, SIG_NS_S4 = 5.0e-4, 2.0e-3

N_cmp = 55.0
ns_ref = 1.0 - 2.0 / N_cmp  # ~ 0.96364

models = [
    {"name": "Palatini_Higgs_lam1e-2 (xi=1.2e8)", "n_s": 0.96015, "r": 6.53e-12},
    {"name": "Palatini_Higgs_lam1e-3 (xi=1.2e7)", "n_s": 0.96061, "r": 6.38e-11},
    {"name": "Palatini_Higgs_alpha1e12 (xi=1e4)", "n_s": ns_ref, "r": 6.61e-8},
    {"name": "Starobinsky_R2 (metric)",           "n_s": ns_ref, "r": 12.0 / N_cmp**2},
    {"name": "alpha_attractor_a=1.0",             "n_s": ns_ref, "r": 12.0 / N_cmp**2},
    {"name": "alpha_attractor_a=0.1",             "n_s": ns_ref, "r": 1.2 / N_cmp**2},
    {"name": "alpha_attractor_a=0.01",            "n_s": ns_ref, "r": 0.12 / N_cmp**2},
]

def delta_sigma(m1, m2, sig_ns, sig_r):
    dchi2 = ((m1["n_s"] - m2["n_s"]) / sig_ns)**2 + ((m1["r"] - m2["r"]) / sig_r)**2
    return float(np.sqrt(dchi2))

pal_ref = models[0]  # Palatini Higgs lam=1e-2, r ~ 6.5e-12
dist_table = []
for m in models[3:]:
    dist_table.append({
        "competitor": m["name"],
        "r_competitor": m["r"],
        "delta_r": abs(m["r"] - pal_ref["r"]),
        "sigma_r_only_LB": abs(m["r"] - pal_ref["r"]) / SIG_R_LB,
        "sigma_r_only_LB_S4": abs(m["r"] - pal_ref["r"]) / SIG_R_S4,
        "sigma_2D_LB": delta_sigma(pal_ref, m, SIG_NS_LB, SIG_R_LB),
        "sigma_2D_LB_S4": delta_sigma(pal_ref, m, SIG_NS_S4, SIG_R_S4),
    })

out = {
    "ew_no_thr": ew_no_thr,
    "ew_thr_Mt172.5_mu2.4e14": ew_thr,
    "cmb_models": models,
    "distinguishability_vs_Palatini_Higgs": dist_table,
}
json_path = "/working_dir/c_ef73b567effb2943/palatini_ew_cmb_summary.json"
with open(json_path, "w") as f:
    json.dump(out, f, indent=2)

print("=== 2-LOOP SM EW VACUUM STABILITY (M_h=125.25 GeV, alpha_s=0.1180, no threshold) ===")
for row in ew_no_thr:
    mi = f"{row['mu_inst_GeV']:.2e}" if row["mu_inst_GeV"] is not None else "STABLE"
    print(f"M_t={row['M_t_GeV']:.2f} GeV: lam_min={row['lam_min']:+.5f}, mu_inst={mi:>10}, "
          f"lam(5e13)={row['lam_at_5e13']:+.5f}, lam(1e16)={row['lam_at_1e16']:+.5f}, lam(M_P)={row['lam_at_MP']:+.5f}")

print(f"\n=== THRESHOLD JUMP SCAN (M_t=172.5 GeV, mu_thr=Lambda_UV^Pal={mu_thr_pal:.2e} GeV) ===")
for row in ew_thr:
    mi = f"{row['mu_inst_GeV']:.2e}" if row["mu_inst_GeV"] is not None else "STABLE"
    print(f"dlam_thr={row['dlam_thr']:+.3f}: lam_min={row['lam_min']:+.5f}, mu_inst={mi:>10}, "
          f"lam(M_P)={row['lam_at_MP']:+.5f}, stable_to_MP={row['stable_to_MP']}")

print("\n=== DISTINGUISHABILITY vs PALATINI HIGGS (r=6.5e-12) AT LITEBIRD + CMB-S4 ===")
for d in dist_table:
    print(f"{d['competitor']:26s}: r={d['r_competitor']:.3e}, "
          f"LB(r-only)={d['sigma_r_only_LB']:.2f}sig, LB+S4(r-only)={d['sigma_r_only_LB_S4']:.2f}sig, "
          f"LB+S4(2D)={d['sigma_2D_LB_S4']:.2f}sig")
print("\nSaved:", json_path)
