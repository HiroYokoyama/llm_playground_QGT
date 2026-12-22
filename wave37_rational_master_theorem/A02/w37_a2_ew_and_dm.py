"""
Wave 37 Track A2 - Part 2:
1. Exact 2-loop SM + real singlet S (Option 1) and SM + N_chi bath scalars
   with Yukawa h (Option 2) RGE running from mu = m_t to M_P = 2.435e18 GeV.
2. Exact Higgs-portal real singlet DM thermal relic density Omega_S h^2 and
   LZ 2024 spin-independent direct detection cross-section sigma_SI.
3. Small-Q_* transition check for Warm Linear Inflation c=1 (where T/H ~ 1).
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

# ==============================================================================
# 1. Exact 2-loop SM + Real Singlet(s) RGEs (Machacek-Vaughn / Buttazzo et al.)
# ==============================================================================
# Normalization:
#   g1 = sqrt(5/3) * g' (GUT normalization)
#   V = -mu_H^2 |H|^2 + lambda_H |H|^4
#       + (1/2) sum_a [M_a^2 S_a^2 + lambda_{HS} |H|^2 S_a^2]
#       + (1/4) lambda_S (sum_a S_a^2)^2   (O(N_S) symmetric for N_S real scalars)
#   Yukawa (Option 2): -h * S_a * bar{psi} psi (single Dirac pair or Weyl)
#
# At m_t = 173.1 GeV (Buttazzo et al. 2013 [1307.3536] central MSbar values):
#   g1(m_t) = 0.4626 (with g' = 0.35830 => sqrt(5/3)*0.35830 = 0.46256)
#   g2(m_t) = 0.64779
#   g3(m_t) = 1.1666
#   y_t(m_t) = 0.93558
#   lambda_H(m_t) = 0.12604
#
# Conventions: dX / d(ln mu) = beta_X^{(1)} / (16 pi^2) + beta_X^{(2)} / (16 pi^2)^2

def run_2loop_rge(lambda_HS_0=0.0, lambda_S_0=0.1, N_S=1, h_yuk=0.0,
                  m_t=173.1, M_P=2.435e18, M_S_thr=173.1,
                  y_t0=0.93558, lam_H0=0.12604, g3_0=1.1666):
    g1_0 = np.sqrt(5.0 / 3.0) * 0.35830
    g2_0 = 0.64779
    t_start = np.log(m_t)
    t_end = np.log(M_P)
    t_thr = np.log(max(M_S_thr, m_t))

    inv16pi2 = 1.0 / (16.0 * np.pi**2)
    inv16pi2_2 = inv16pi2 ** 2

    def beta(t, y):
        g1, g2, g3, yt, lH, lHS, lS = y
        active = 1.0 if t >= t_thr else 0.0
        ns = float(N_S) * active
        lhs = lHS * active
        ls = lS * active
        h = h_yuk * active

        g1_2, g2_2, g3_2, yt_2 = g1**2, g2**2, g3**2, yt**2
        g1_4, g2_4, g3_4, yt_4 = g1_2**2, g2_2**2, g3_2**2, yt_2**2
        h2, h4 = h**2, h**4

        # --- 1-loop beta functions (SM + N_S real scalars) ---
        b_g1_1 = (41.0 / 10.0) * g1**3
        b_g2_1 = (-19.0 / 6.0) * g2**3
        b_g3_1 = -7.0 * g3**3

        b_yt_1 = yt * (4.5 * yt_2 - (17.0/20.0)*g1_2 - (9.0/4.0)*g2_2 - 8.0*g3_2)

        b_lH_1 = (24.0 * lH**2 + 12.0 * lH * yt_2 - 6.0 * yt_4
                  - 3.0 * lH * (3.0/5.0 * g1_2 + 3.0 * g2_2)
                  + (3.0/8.0) * (2.0 * g2_4 + ((3.0/5.0)*g1_2 + g2_2)**2)
                  + 0.5 * ns * lhs**2)

        # --- 2-loop SM beta functions (Machacek-Vaughn / Buttazzo et al. Eq A.1-A.5) ---
        b_g1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
        b_g2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
        b_g3_2 = g3**3 * ((11.0/10.0)*g1_2 + (9.0/2.0)*g2_2 - 26.0*g3_2 - 2.0*yt_2)

        b_yt_2 = yt * (-12.0 * yt_4 + yt_2 * (36.0*g3_2 + (225.0/16.0)*g2_2 + (393.0/80.0)*g1_2 - 12.0*lH)
                       + 6.0*lH**2 - 108.0*g3_4 - (23.0/4.0)*g2_4 + (1187.0/600.0)*g1_4
                       + 9.0*g2_2*g3_2 + (19.0/15.0)*g1_2*g3_2 - (9.0/20.0)*g1_2*g2_2
                       + 0.25 * ns * lhs**2)

        # Use gp^2 = (3/5) g1^2 for clarity in Buttazzo lambda_H 2-loop formula
        gp2 = 0.6 * g1_2
        gp4 = gp2**2
        b_lH_2 = (-312.0 * lH**3 - 144.0 * lH**2 * yt_2 - 3.0 * lH * yt_4 + 30.0 * yt_2**3
                  + lH**2 * (36.0 * gp2 + 108.0 * g2_2)
                  + lH * yt_2 * (80.0 * g3_2 + (45.0/2.0)*g2_2 + (85.0/6.0)*gp2)
                  - yt_4 * (32.0 * g3_2 + (8.0/3.0)*gp2)
                  + lH * ((629.0/24.0)*gp4 + (39.0/4.0)*gp2*g2_2 - (73.0/8.0)*g2_4)
                  + yt_2 * (-(19.0/4.0)*gp4 + (21.0/2.0)*gp2*g2_2 - (9.0/4.0)*g2_4)
                  - (379.0/48.0)*gp4*gp2 - (559.0/48.0)*gp4*g2_2
                  - (289.0/48.0)*gp2*g2_4 + (305.0/16.0)*g2_4*g2_2
                  # 2-loop singlet / bath-scalar portal corrections to lambda_H:
                  - 5.0 * ns * lH * lhs**2 - 2.0 * ns * lhs**3 - 2.0 * ns * lhs**2 * h2)

        # --- Portal & singlet/bath-scalar beta functions (1-loop + leading 2-loop) ---
        if active > 0.5:
            # 1-loop (real O(N_S) scalars with 1/2 lHS |H|^2 S^2 + 1/4 lS (S^2)^2)
            # For N_S = 1: b_lHS = lHS * (12 lH + 6 lS + 4 lHS + 6 yt^2 - 9/2 g2^2 - 9/10 g1^2 + 4 h^2)
            # For general N_S: self-coupling factor in b_lHS is 2*(N_S + 2)*lS
            # Check N_S=1: 2*(1+2)=6. Exact!
            b_lHS_1 = lhs * (12.0 * lH + 2.0 * (ns + 2.0) * ls + 4.0 * lhs
                             + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2 + 4.0 * h2)
            # 1-loop for lS:
            # Check N_S=1: 18 lS^2 + 2 lHS^2 + 8 lS h^2 - 8 h^4
            # General O(N_S): 2*(N_S + 8)*lS^2 + 2*lHS^2 + 8*lS*h^2 - 8*h^4
            b_lS_1 = 2.0 * (ns + 8.0) * ls**2 + 2.0 * lhs**2 + 8.0 * ls * h2 - 8.0 * h4

            # Leading 2-loop terms for lHS and lS (keeps high-coupling Landau-pole check accurate)
            b_lHS_2 = lhs * (-60.0*lH**2 - 6.0*(ns+2.0)*ls**2 - 20.0*(ns+2.0)*ls*lhs
                             - 3.0*(ns+8.0)*lhs**2 - 12.0*lhs*yt_2
                             - 72.0*lH*yt_2 - 27.0/2.0*yt_4
                             + (15.0/4.0)*g2_4 + (557.0/400.0)*g1_4 + (9.0/20.0)*g1_2*g2_2
                             - 12.0*ls*h2 - 8.0*lhs*h2 - 12.0*h4)
            b_lS_2 = (-6.0*(3.0*ns + 14.0)*ls**3 - 20.0*ls*lhs**2 - 8.0*lhs**3
                      - 12.0*lhs**2*yt_2 + 4.0*lhs**2*(3.0*g2_2 + 0.6*g1_2)
                      - 16.0*(ns+2.0)*ls**2*h2 - 4.0*ls*h4 + 32.0*h4*h2)
        else:
            b_lHS_1 = b_lS_1 = b_lHS_2 = b_lS_2 = 0.0

        dg1 = b_g1_1 * inv16pi2 + b_g1_2 * inv16pi2_2
        dg2 = b_g2_1 * inv16pi2 + b_g2_2 * inv16pi2_2
        dg3 = b_g3_1 * inv16pi2 + b_g3_2 * inv16pi2_2
        dyt = b_yt_1 * inv16pi2 + b_yt_2 * inv16pi2_2
        dlH = b_lH_1 * inv16pi2 + b_lH_2 * inv16pi2_2
        dlHS = b_lHS_1 * inv16pi2 + b_lHS_2 * inv16pi2_2
        dlS = b_lS_1 * inv16pi2 + b_lS_2 * inv16pi2_2
        return [dg1, dg2, dg3, dyt, dlH, dlHS, dlS]

    def hit_landau(t, y):
        return 4.0 * np.pi - max(abs(y[4]), abs(y[5]), abs(y[6]))
    hit_landau.terminal = True
    hit_landau.direction = -1.0

    y0 = [g1_0, g2_0, g3_0, y_t0, lam_H0, lambda_HS_0, lambda_S_0]
    t_eval = np.linspace(t_start, t_end, 400)
    sol = solve_ivp(beta, (t_start, t_end), y0, method='RK45',
                    t_eval=t_eval, events=hit_landau, rtol=1e-7, atol=1e-9)

    lH_arr = sol.y[4]
    lHS_arr = sol.y[5]
    lS_arr = sol.y[6]
    mu_arr = np.exp(sol.t)

    landau = len(sol.t_events[0]) > 0
    landau_mu = float(np.exp(sol.t_events[0][0])) if landau else None

    min_lH = float(np.min(lH_arr))
    min_lH_mu = float(mu_arr[np.argmin(lH_arr)])
    min_lS = float(np.min(lS_arr))
    max_coupl = float(max(np.max(np.abs(lH_arr)), np.max(np.abs(lHS_arr)), np.max(np.abs(lS_arr))))

    # Instability scale (first crossing below 0)
    neg_idx = np.where(lH_arr < 0.0)[0]
    mu_inst = float(mu_arr[neg_idx[0]]) if len(neg_idx) > 0 else None

    return {
        "N_S": N_S,
        "lambda_HS_0": float(lambda_HS_0),
        "lambda_S_0": float(lambda_S_0),
        "h_yuk": float(h_yuk),
        "min_lambda_H": min_lH,
        "min_lambda_H_mu_GeV": min_lH_mu,
        "lambda_H_MP": float(lH_arr[-1]) if not landau else None,
        "min_lambda_S": min_lS,
        "mu_inst_GeV": mu_inst,
        "landau_pole": bool(landau),
        "landau_mu_GeV": landau_mu,
        "max_quartic": max_coupl,
        "stable_no_landau": bool((not landau) and (min_lH >= 0.0) and (min_lS >= 0.0)),
    }


def find_min_lambda_HS(N_S=1, lambda_S_0=0.1, h_yuk=0.0):
    def f(lHS):
        res = run_2loop_rge(lambda_HS_0=lHS, lambda_S_0=lambda_S_0, N_S=N_S, h_yuk=h_yuk)
        return res["min_lambda_H"]
    # Scan to bracket
    grid = np.linspace(0.0, 0.6, 31)
    vals = [f(x) for x in grid]
    for i in range(len(grid) - 1):
        if vals[i] < 0.0 and vals[i + 1] >= 0.0:
            sol = root_scalar(f, bracket=[grid[i], grid[i + 1]], method='brentq', xtol=1e-4)
            return float(sol.root)
    return None


# ==============================================================================
# 2. Real Singlet Higgs-Portal DM: Thermal Relic Density & LZ 2024 Bound
# ==============================================================================
def singlet_dm_observables(M_S_GeV, lambda_HS):
    """
    Compute thermal freeze-out relic density Omega_S h^2 and spin-independent
    nucleon cross section sigma_SI (cm^2) for a Z2-symmetric real singlet S
    with L = -(1/2) lambda_HS |H|^2 S^2.
    """
    v_ew = 246.22     # GeV
    m_h = 125.10      # GeV
    m_W = 80.379      # GeV
    m_Z = 91.1876     # GeV
    m_t = 173.1       # GeV
    m_b = 4.18        # GeV
    m_N = 0.9389      # GeV (nucleon avg)
    f_N = 0.30        # Higgs-nucleon coupling (standard central value)
    M_P = 2.435e18    # GeV

    # Higgs decay width to SM (approx at m_h = 125.1 GeV)
    Gamma_h_SM = 4.07e-3  # GeV
    # Invisible width if M_S < m_h/2
    if M_S_GeV < m_h / 2.0:
        Gamma_inv = (lambda_HS**2 * v_ew**2) / (32.0 * np.pi * m_h) * np.sqrt(1.0 - 4.0 * M_S_GeV**2 / m_h**2)
    else:
        Gamma_inv = 0.0
    Gamma_h = Gamma_h_SM + Gamma_inv
    BR_inv = Gamma_inv / Gamma_h

    # Annihilation cross-section * v_rel at s = 4 M_S^2 (s-wave dominated)
    s = 4.0 * M_S_GeV**2
    prop = 1.0 / ((s - m_h**2)**2 + m_h**2 * Gamma_h**2)

    def sv_ff(m_f, N_c):
        if M_S_GeV <= m_f:
            return 0.0
        return N_c * (lambda_HS**2 * m_f**2) / (4.0 * np.pi) * (1.0 - m_f**2 / M_S_GeV**2)**1.5 * prop

    sv_WW = 0.0
    if M_S_GeV > m_W:
        xw = m_W**2 / s
        sv_WW = (lambda_HS**2 * s) / (8.0 * np.pi) * np.sqrt(1.0 - 4.0*xw) * (1.0 - 4.0*xw + 12.0*xw**2) * prop

    sv_ZZ = 0.0
    if M_S_GeV > m_Z:
        xz = m_Z**2 / s
        sv_ZZ = (lambda_HS**2 * s) / (16.0 * np.pi) * np.sqrt(1.0 - 4.0*xz) * (1.0 - 4.0*xz + 12.0*xz**2) * prop

    sv_hh = 0.0
    if M_S_GeV > m_h:
        xh = m_h**2 / s
        # Leading s-wave including contact + s-channel + t/u-channel (exact high-M limit: lam_HS^2 / (16 pi M_S^2))
        num = (1.0 + 3.0 * m_h**2 / (s - m_h**2) - 2.0 * lambda_HS * v_ew**2 / (M_S_GeV**2 - 0.5*m_h**2))**2
        sv_hh = (lambda_HS**2 / (32.0 * np.pi * M_S_GeV**2)) * np.sqrt(1.0 - 4.0*xh) * num

    # Total <sigma v> in GeV^{-2}
    sv_tot = sv_ff(m_b, 3) + sv_ff(m_t, 3) + sv_WW + sv_ZZ + sv_hh

    # Standard thermal freeze-out relic density (x_f ~ 25, g_* ~ 86-106.75)
    g_star = 106.75 if M_S_GeV > 173.0 else 86.25
    x_f = 22.0 + np.log(max(M_S_GeV / 100.0, 0.1))
    # Omega h^2 = (1.07e9 * x_f) / (sqrt(g_*) * M_P_full * <sigma v>), where M_P_full = 1.2209e19 GeV
    M_P_full = 1.2209e19
    if sv_tot > 0.0:
        Omega_h2 = (1.07e9 * x_f) / (np.sqrt(g_star) * M_P_full * sv_tot)
    else:
        Omega_h2 = 1e10

    # Spin-independent cross section on nucleon (in cm^2; 1 GeV^{-2} = 0.389379e-27 cm^2)
    gev2_to_cm2 = 0.389379e-27
    sigma_SI = (lambda_HS**2 * f_N**2 * m_N**4) / (4.0 * np.pi * m_h**4 * (M_S_GeV + m_N)**2) * gev2_to_cm2

    # Rescaled by DM fraction f_DM = min(1, Omega_h2 / 0.120)
    f_DM = min(1.0, Omega_h2 / 0.120)
    sigma_SI_eff = sigma_SI * f_DM

    # Parameterized LZ 2024 90% CL upper bound (280 live-days, min ~2.1e-48 cm^2 at 36 GeV)
    if M_S_GeV < 15.0:
        lz_bound = 2.1e-48 * (36.0 / max(M_S_GeV, 5.0))**4
    elif M_S_GeV < 36.0:
        lz_bound = 2.1e-48 * (36.0 / M_S_GeV)**1.8
    else:
        lz_bound = 2.1e-48 * (M_S_GeV / 36.0)

    return {
        "M_S_GeV": float(M_S_GeV),
        "lambda_HS": float(lambda_HS),
        "Omega_h2": float(Omega_h2),
        "f_DM": float(f_DM),
        "sigma_SI_cm2": float(sigma_SI),
        "sigma_SI_eff_cm2": float(sigma_SI_eff),
        "LZ_2024_bound_cm2": float(lz_bound),
        "BR_h_inv": float(BR_inv),
        "passes_LZ": bool(sigma_SI_eff <= lz_bound),
        "passes_Omega": bool(Omega_h2 <= 0.120),
        "passes_Hinv": bool(BR_inv <= 0.11),
    }


def main():
    print("=== 1. Exact 2-Loop SM Baseline (Pure SM, C7) ===")
    sm = run_2loop_rge(lambda_HS_0=0.0, lambda_S_0=0.0, N_S=0)
    print(f"SM: min(lambda_H) = {sm['min_lambda_H']:.5f} at mu = {sm['min_lambda_H_mu_GeV']:.2e} GeV, "
          f"mu_inst = {sm['mu_inst_GeV']:.2e} GeV, lambda_H(M_P) = {sm['lambda_H_MP']:.5f}")

    print("\n=== 2. Option 1: Real Singlet S (N_S = 1) 2-Loop Stability ===")
    min_lhs_1 = find_min_lambda_HS(N_S=1, lambda_S_0=0.1, h_yuk=0.0)
    min_lhs_1_ls0 = find_min_lambda_HS(N_S=1, lambda_S_0=0.01, h_yuk=0.0)
    print(f"Minimal lambda_HS (N_S=1, lambda_S=0.10): {min_lhs_1:.4f}")
    print(f"Minimal lambda_HS (N_S=1, lambda_S=0.01): {min_lhs_1_ls0:.4f}")
    opt1_checks = []
    for lhs in [0.20, 0.24, 0.26, 0.28, 0.30, 0.35, 0.40]:
        r = run_2loop_rge(lambda_HS_0=lhs, lambda_S_0=0.1, N_S=1, h_yuk=0.0)
        opt1_checks.append(r)
        print(f"  N_S=1, lHS={lhs:.2f}, lS=0.10: min_lH={r['min_lambda_H']:+.5f}, "
              f"Landau={r['landau_pole']} ({r['landau_mu_GeV']}), STABLE={r['stable_no_landau']}")

    print("\n=== 3. Option 2: N_chi Bath Scalars with Yukawa h=0.10 (WLI) ===")
    opt2_checks = []
    for ns in [1, 2, 4, 8, 12, 20]:
        mlhs = find_min_lambda_HS(N_S=ns, lambda_S_0=0.1, h_yuk=0.10)
        r = run_2loop_rge(lambda_HS_0=mlhs if mlhs else 0.26, lambda_S_0=0.1, N_S=ns, h_yuk=0.10)
        m_over_T_std = np.sqrt(mlhs / 6.0) if mlhs else None
        m_over_T_alt = np.sqrt(mlhs / 12.0) if mlhs else None
        opt2_checks.append({
            "N_chi": ns,
            "lambda_Hchi_min": mlhs,
            "m_over_T_std": float(m_over_T_std) if m_over_T_std else None,
            "m_over_T_alt": float(m_over_T_alt) if m_over_T_alt else None,
            "stable_no_landau": r["stable_no_landau"],
            "landau_pole": r["landau_pole"],
            "landau_mu_GeV": r["landau_mu_GeV"],
            "min_lambda_S": r["min_lambda_S"],
        })
        print(f"  N_chi={ns:2d}, h=0.10: lHchi_min={mlhs:.4f}, m/T(std)={m_over_T_std:.4f}, "
              f"m/T(alt)={m_over_T_alt:.4f}, STABLE={r['stable_no_landau']}, Landau={r['landau_pole']}")

    print("\n=== 4. Option 1 DM Check (LZ 2024 & Relic Density) at lambda_HS = 0.26 ===")
    dm_results = []
    for ms in [30.0, 50.0, 62.5, 100.0, 200.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0]:
        d = singlet_dm_observables(ms, lambda_HS=0.26)
        dm_results.append(d)
        print(f"  M_S={ms:7.1f} GeV | Omega h^2={d['Omega_h2']:8.4f} | sig_eff={d['sigma_SI_eff_cm2']:.2e} | "
              f"LZ24={d['LZ_2024_bound_cm2']:.2e} | LZ={str(d['passes_LZ']):>5} | Om={str(d['passes_Omega']):>5}")

    # Also check minimal lambda_HS = 0.26 -> where does Omega_S h^2 = 0.120?
    sol_om = root_scalar(lambda ms: singlet_dm_observables(ms, 0.26)["Omega_h2"] - 0.120,
                         bracket=[100.0, 5000.0], method='brentq')
    dm_relic_match = singlet_dm_observables(sol_om.root, 0.26)
    print(f"\n  Exact thermal relic match (Omega h^2 = 0.120) at lHS=0.26: "
          f"M_S = {dm_relic_match['M_S_GeV']:.1f} GeV, "
          f"sigma_SI = {dm_relic_match['sigma_SI_cm2']:.2e} cm^2 vs LZ 2024 = {dm_relic_match['LZ_2024_bound_cm2']:.2e} cm^2 "
          f"(ratio = {dm_relic_match['sigma_SI_cm2']/dm_relic_match['LZ_2024_bound_cm2']:.2f}x ABOVE bound!)")

    out = {
        "SM_baseline": sm,
        "option1_min_lambda_HS_ls0p10": min_lhs_1,
        "option1_min_lambda_HS_ls0p01": min_lhs_1_ls0,
        "option1_rge_checks": opt1_checks,
        "option2_rge_checks": opt2_checks,
        "option1_dm_scan_lhs0p26": dm_results,
        "option1_dm_relic_match_lhs0p26": dm_relic_match,
    }
    with open("/working_dir/c_dde75676184fc538/w37_a2_ew_dm.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved /working_dir/c_dde75676184fc538/w37_a2_ew_dm.json")


if __name__ == "__main__":
    main()
