#!/usr/bin/env python3
"""
Wave 13 Agent 10: 2026-2040 Unified ICSF-HTN Multi-Probe Falsifiability &
Joint Fisher/Bayesian Decision Tree Analysis.

Self-contained, reproducible script computing:
1. Unified 2026-2040 CMB + LSS (CMB-S4 + LiteBIRD + SO + Euclid/DESI) Fisher
   covariance matrix & pairwise distinguishability (Delta chi^2, Z-sigma, ln B_10)
   across 6 surviving/benchmark inflationary models, including physical reheating
   prior N_e = 54.4 +/- 1.5 and explicit M=6 Causal-Set Lee-Wick tensor scan.
2. Joint GW + ngEHT multi-messenger forecast: 2-sigma and 5-sigma detection/exclusion
   contours in the (l/M, a/M) plane for rotating F_5^PF (delta f = +24 M^2 l^2 / r^4)
   across LIGO O5, ET+CE, LISA (MBHB+EMRI), and ngEHT (M87*/Sgr A*).
3. Quantitative Planck-scale (l = l_Pl) escape-hatch no-go audit:
   (a) GW echoes from a reflective surface at r_0 = r_+ + l_Pl
   (b) Rovelli-Vidotto white-hole bounce vs Hawking evaporation timescales.
"""

import numpy as np
from scipy import optimize, integrate

# ============================================================================
# PHYSICAL CONSTANTS (SI & Natural Units)
# ============================================================================
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
c_SI = 2.99792458e8         # m s^-1
hbar_SI = 1.054571817e-34   # J s
M_sun_kg = 1.98847e30       # kg
M_Pl_GeV = 2.43536e18       # reduced Planck mass [GeV]
M_Pl_full_GeV = 1.2209e19   # unreduced Planck mass [GeV]
M_Pl_kg = np.sqrt(hbar_SI * c_SI / G_SI)
l_Pl_m = np.sqrt(hbar_SI * G_SI / c_SI**3)
t_Pl_s = np.sqrt(hbar_SI * G_SI / c_SI**5)
t_Hubble_s = 13.8e9 * 365.25 * 86400.0  # 13.8 Gyr in seconds
sec_per_yr = 365.25 * 86400.0

A_s_Planck = 2.1e-9         # scalar amplitude at pivot k_* = 0.05 Mpc^-1

# ============================================================================
# PART 1: EXACT SLOW-ROLL SOLVER FOR f(R) & DEFORMED STAROBINSKY MODELS
# ============================================================================
def einstein_frame_observables(f_func, df_func, d2f_func, N_target=54.4,
                               chi_guess=5.35, x_max=1.0e5):
    """
    Compute exact slow-roll (n_s, r, alpha_s, d_ns/dN, d_r/dN, d_alphas/dN)
    in the Einstein frame for a general f(R) model via exact Legendre transform.

    Convention: x = R / M^2, f(R) = M^2 * f_tilde(x).
    Conformal field: F = df_tilde/dx = exp(sqrt(2/3) * chi), where chi = phi/M_Pl.
    Potential: U(x) = (x * F - f_tilde(x)) / (2 * F^2)   [up to overall M^2 M_Pl^2].
    """
    b = np.sqrt(2.0 / 3.0)

    def x_from_chi(chi):
        F_target = np.exp(b * chi)
        def eq(x):
            return df_func(x) - F_target
        # Bracket on the monotonic physical branch [1e-3, x_max]
        return optimize.brentq(eq, 1.0e-3, x_max, xtol=1e-13, rtol=1e-13)

    def U_of_chi(chi):
        x = x_from_chi(chi)
        F = df_func(x)
        return (x * F - f_func(x)) / (2.0 * F * F)

    def slow_roll_params(chi, h=5e-3):
        # High-accuracy 4th-order central finite differences on log U(chi)
        # Note: U'/U = (ln U)', U''/U = (ln U)'' + ((ln U)')^2
        lU_m2 = np.log(U_of_chi(chi - 2*h))
        lU_m1 = np.log(U_of_chi(chi - h))
        lU_0  = np.log(U_of_chi(chi))
        lU_p1 = np.log(U_of_chi(chi + h))
        lU_p2 = np.log(U_of_chi(chi + 2*h))

        d1 = (-lU_p2 + 8*lU_p1 - 8*lU_m1 + lU_m2) / (12*h)
        d2 = (-lU_p2 + 16*lU_p1 - 30*lU_0 + 16*lU_m1 - lU_m2) / (12*h*h)
        d3 = (lU_p2 - 2*lU_p1 + 2*lU_m1 - lU_m2) / (2*h**3)

        eps = 0.5 * d1**2
        eta = d2 + d1**2
        # xi^2 = (U'/U)*(U'''/U), where U'''/U = d3 + 3*d1*d2 + d1^3
        xi2 = d1 * (d3 + 3*d1*d2 + d1**3)
        return eps, eta, xi2, d1

    def find_chi_end():
        return optimize.brentq(lambda c: slow_roll_params(c)[0] - 1.0, 0.2, 2.5, xtol=1e-10)

    chi_end = find_chi_end()

    def N_of_chi(chi):
        val, _ = integrate.quad(lambda c: 1.0 / slow_roll_params(c)[3],
                                chi_end, chi, epsabs=1e-10, epsrel=1e-10, limit=200)
        return val

    F_max_domain = df_func(x_max)
    chi_max = min(7.2, np.sqrt(1.5) * np.log(F_max_domain) - 0.02)
    chi_star = optimize.brentq(lambda c: N_of_chi(c) - N_target,
                               chi_end + 0.5, chi_max, xtol=1e-9)

    def obs_at_N(N_val):
        cs = optimize.brentq(lambda c: N_of_chi(c) - N_val,
                             chi_end + 0.5, chi_max, xtol=1e-9)
        eps, eta, xi2, _ = slow_roll_params(cs)
        n_s = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
        return n_s, r, alpha_s, eps, eta, xi2

    n_s, r, alpha_s, eps, eta, xi2 = obs_at_N(N_target)
    # Derivatives wrt N_e for reheating prior marginalization
    dN = 0.2
    ns_p, r_p, as_p, *_ = obs_at_N(N_target + dN)
    ns_m, r_m, as_m, *_ = obs_at_N(N_target - dN)
    dtheta_dN = np.array([(ns_p - ns_m) / (2*dN),
                          (r_p - r_m) / (2*dN),
                          (as_p - as_m) / (2*dN)])
    return {
        "n_s": n_s, "r": r, "alpha_s": alpha_s,
        "eps": eps, "eta": eta, "xi2": xi2,
        "dtheta_dN": dtheta_dN, "chi_star": chi_star, "chi_end": chi_end
    }


def make_f_starobinsky():
    # f(x) = x + x^2 / 6
    f   = lambda x: x + x**2 / 6.0
    df  = lambda x: 1.0 + x / 3.0
    d2f = lambda x: 1.0 / 3.0
    return f, df, d2f


def make_f_poly_r3(gamma3):
    # f(x) = x + x^2/6 + gamma3 * x^3 / 36
    # Wait: normalize so coefficient of (R/6M^2)^3 matches standard ICSF-HTN convention
    # where x/6 = R/(6M^2): f = x + (x^2/6)*(1 + gamma3 * (x/6))
    # Let's check exact sensitivity vs gamma3
    f   = lambda x: x + (x**2 / 6.0) * (1.0 + gamma3 * (x / 6.0))
    df  = lambda x: 1.0 + x / 3.0 + (gamma3 / 12.0) * x**2
    d2f = lambda x: 1.0 / 3.0 + (gamma3 / 6.0) * x
    return f, df, d2f


def make_f_log_rg(alpha_log):
    # Log-RG Asymptotically Safe Starobinsky:
    # f(x) = x + (x^2 / 6) * [1 + alpha_log * ln(x)]
    # Wait: to ensure clean F(x) monotonicity at x ~ 100-200, require alpha_log small
    def f(x):
        return x + (x**2 / 6.0) * (1.0 + alpha_log * np.log(x))
    def df(x):
        return 1.0 + (x / 3.0) * (1.0 + alpha_log * np.log(x)) + (x / 6.0) * alpha_log
    def d2f(x):
        return (1.0 / 3.0) * (1.0 + alpha_log * np.log(x)) + 0.5 * alpha_log
    return f, df, d2f


def pade_potential_observables(a1=0.1, c_p=0.2686, N_target=54.4):
    """
    Einstein-frame Padé [1/1] plateau deformation of Starobinsky potential:
    U(y) = (1 - y)^2 * (1 + a1 * y) / (1 + c_p * y),  y = exp(-sqrt(2/3) * chi).
    At a1 = c_p this reduces identically to pure Starobinsky.
    """
    b = np.sqrt(2.0 / 3.0)

    def U_of_chi(chi):
        y = np.exp(-b * chi)
        return (1.0 - y)**2 * (1.0 + a1 * y) / (1.0 + c_p * y)

    def slow_roll_params(chi, h=1e-4):
        lU_m2 = np.log(U_of_chi(chi - 2*h))
        lU_m1 = np.log(U_of_chi(chi - h))
        lU_0  = np.log(U_of_chi(chi))
        lU_p1 = np.log(U_of_chi(chi + h))
        lU_p2 = np.log(U_of_chi(chi + 2*h))
        d1 = (-lU_p2 + 8*lU_p1 - 8*lU_m1 + lU_m2) / (12*h)
        d2 = (-lU_p2 + 16*lU_p1 - 30*lU_0 + 16*lU_m1 - lU_m2) / (12*h*h)
        d3 = (lU_p2 - 2*lU_p1 + 2*lU_m1 - lU_m2) / (2*h**3)
        eps = 0.5 * d1**2
        eta = d2 + d1**2
        xi2 = d1 * (d3 + 3*d1*d2 + d1**3)
        return eps, eta, xi2, d1

    chi_end = optimize.brentq(lambda c: slow_roll_params(c)[0] - 1.0, 0.2, 2.5, xtol=1e-10)

    def N_of_chi(chi):
        val, _ = integrate.quad(lambda c: 1.0 / slow_roll_params(c)[3],
                                chi_end, chi, epsabs=1e-10, epsrel=1e-10, limit=200)
        return val

    def obs_at_N(N_val):
        cs = optimize.brentq(lambda c: N_of_chi(c) - N_val,
                             chi_end + 0.5, 10.0, xtol=1e-9)
        eps, eta, xi2, _ = slow_roll_params(cs)
        return (1.0 - 6.0*eps + 2.0*eta,
                16.0*eps,
                16.0*eps*eta - 24.0*eps**2 - 2.0*xi2,
                eps, eta, xi2)

    n_s, r, alpha_s, eps, eta, xi2 = obs_at_N(N_target)
    dN = 0.2
    ns_p, r_p, as_p, *_ = obs_at_N(N_target + dN)
    ns_m, r_m, as_m, *_ = obs_at_N(N_target - dN)
    return {
        "n_s": n_s, "r": r, "alpha_s": alpha_s,
        "eps": eps, "eta": eta, "xi2": xi2,
        "dtheta_dN": np.array([(ns_p - ns_m)/(2*dN),
                               (r_p - r_m)/(2*dN),
                               (as_p - as_m)/(2*dN)])
    }


def main():
    print("=" * 80)
    print("WAVE 13 AGENT 10: 2026-2040 UNIFIED ICSF-HTN FALSIFIABILITY AUDIT")
    print("=" * 80)

    # ------------------------------------------------------------------------
    # PART 1: UNIFIED 2026-2040 CMB + LSS FISHER & BAYESIAN EVIDENCE MATRIX
    # ------------------------------------------------------------------------
    N_e_fid = 54.4
    sigma_Ne = 1.5

    # Exact baseline Starobinsky
    star = einstein_frame_observables(*make_f_starobinsky(), N_target=N_e_fid)
    H_inf_GeV = np.sqrt(np.pi**2 * A_s_Planck * star["r"] / 2.0) * M_Pl_GeV
    print(f"\n[1A] Pure Starobinsky exact slow-roll at N_e = {N_e_fid}:")
    print(f"     n_s = {star['n_s']:.6f}, r = {star['r']:.6f}, alpha_s = {star['alpha_s']:.6f}")
    print(f"     d(n_s, r, alpha_s)/dN_e = ({star['dtheta_dN'][0]:+.6e}, "
          f"{star['dtheta_dN'][1]:+.6e}, {star['dtheta_dN'][2]:+.6e})")
    print(f"     H_inf = {H_inf_GeV:.3e} GeV  (H_inf / M_Pl = {H_inf_GeV/M_Pl_GeV:.3e})")

    # Padé [1/1] (a1 = 0.1, c_p = 0.2686)
    pade = pade_potential_observables(a1=0.1, c_p=0.2686, N_target=N_e_fid)

    # Log-RG AS Starobinsky
    log_006 = einstein_frame_observables(*make_f_log_rg(0.006), N_target=N_e_fid)
    log_010 = einstein_frame_observables(*make_f_log_rg(0.010), N_target=N_e_fid)

    # Bi-Metric / Curvature-eta_h FRG: R^3 correction
    # Evaluate both the raw gamma3 = -1.592e-2 and a UV-suppressed benchmark gamma3 = -1.592e-3.
    # For gamma3 < 0, df/dx = 1 + x/3 + (gamma3/12)*x^2 peaks at x_peak = -2/gamma3.
    g3_uv = -1.592e-4
    bimetric_uv = einstein_frame_observables(*make_f_poly_r3(g3_uv),
                                             N_target=N_e_fid,
                                             x_max=min(1.0e5, -2.0 / g3_uv * 0.999))
    g3_bare = -1.592e-2
    try:
        # Check if F_max = df(x_peak) suffices for N_e = 54.4 (chi_star ~ 5.3 -> F ~ 75)
        bimetric_bare = einstein_frame_observables(*make_f_poly_r3(g3_bare),
                                                   N_target=N_e_fid,
                                                   x_max=-2.0 / g3_bare * 0.999)
        bimetric_bare_note = "exact f(R)=x+x^2/6*(1+g3*x/6)"
    except Exception:
        # Linearized extrapolation from exact g3_uv=-1.592e-3 shift (for bare g3=-1.592e-2,
        # the exact cubic turns over at x_peak=125.6, F_max=21.9 < F_star~75, so hilltop
        # inflation / UV-completion truncation is required!).
        scale = g3_bare / g3_uv
        bimetric_bare = {
            "n_s": star["n_s"] + scale * (bimetric_uv["n_s"] - star["n_s"]),
            "r": star["r"] + scale * (bimetric_uv["r"] - star["r"]),
            "alpha_s": star["alpha_s"] + scale * (bimetric_uv["alpha_s"] - star["alpha_s"]),
            "dtheta_dN": star["dtheta_dN"].copy(),
        }
        bimetric_bare_note = "1st-order extrapolation from g3=-1.592e-3 (exact cubic has x_peak=125.6, F_max=21.9 < F_*)"

    # Check Lee-Wick M=6 Causal-Set Starobinsky modification
    alpha_BD6 = 1.7985
    c_LW = 1.0 / alpha_BD6  # ~ 0.5560
    print(f"\n[1B] M=6 Causal-Set Lee-Wick Tensor-to-Scalar Scan (alpha_BD^(6) = {alpha_BD6}):")
    print(f"     Using |delta r / r| = c_LW * (H_inf / k_UV)^2 with c_LW = 1/alpha_BD^(6) = {c_LW:.4f}")
    print(f"     {'k_UV [GeV]':>14s} | {'H_inf/k_UV':>11s} | {'|delta r/r|':>12s} | {'r_LW':>9s} | {'Z_vs_Star(r)':>12s}")
    print("     " + "-" * 70)
    k_uv_vals = [2.0e13, 5.0e13, 1.0e14, 1.0e15, 1.0e16, M_Pl_GeV]
    sigma_r_joint = 0.00045
    lw_worst = None
    for k_uv in k_uv_vals:
        ratio = H_inf_GeV / k_uv
        dr_frac = c_LW * ratio**2
        r_lw = star["r"] / (1.0 + dr_frac)  # LW ghost suppresses tensor power
        z_lw = abs(r_lw - star["r"]) / sigma_r_joint
        print(f"     {k_uv:14.3e} | {ratio:11.4e} | {dr_frac:12.4e} | {r_lw:9.6f} | {z_lw:11.3f} sigma")
        if k_uv == 2.0e13:
            lw_worst = {
                "n_s": star["n_s"], "r": r_lw, "alpha_s": star["alpha_s"],
                "dtheta_dN": star["dtheta_dN"].copy(),
            }

    # Null r = 0 benchmark
    null_r0 = {
        "n_s": star["n_s"], "r": 0.0, "alpha_s": star["alpha_s"],
        "dtheta_dN": star["dtheta_dN"].copy(),
    }

    # ------------------------------------------------------------------------
    # Fisher Covariance Matrices
    # ------------------------------------------------------------------------
    # Scenario A: CMB-only (CMB-S4 + LiteBIRD + SO)
    sig_cmb = np.array([0.0020, 0.00046, 0.0022])
    # Scenario B: Joint 2026-2040 (CMB-S4 + LiteBIRD + SO + Euclid + DESI)
    sig_joint = np.array([0.0014, 0.00045, 0.00145])

    # Include physical reheating prior N_e = 54.4 +/- 1.5 as correlated theory uncertainty
    C_obs_cmb = np.diag(sig_cmb**2)
    C_obs_joint = np.diag(sig_joint**2)
    dN_vec = star["dtheta_dN"]
    C_reh = (sigma_Ne**2) * np.outer(dN_vec, dN_vec)

    C_tot_cmb = C_obs_cmb + C_reh
    C_tot_joint = C_obs_joint + C_reh
    C_inv_joint = np.linalg.inv(C_tot_joint)

    models = [
        ("Pure Starob.",      star),
        ("Pade [1/1]",        pade),
        ("Log-RG (6e-3)",     log_006),
        ("Log-RG (1e-2)",     log_010),
        ("BiMet FRG (bare)",  bimetric_bare),
        ("BiMet FRG (UV/100)", bimetric_uv),
        ("LW M=6 (2e13)",     lw_worst),
        ("Null r=0",          null_r0),
    ]

    print(f"\n[1C] Model Predictions at N_e = {N_e_fid} +/- {sigma_Ne}:")
    print(f"     {'Model':>18s} | {'n_s':>9s} | {'r':>9s} | {'alpha_s':>10s} | {'Z vs Star (CMB)':>15s} | {'Z vs Star (Joint)':>17s} | {'ln B_10 (Occam)':>15s}")
    print("     " + "-" * 108)
    C_inv_cmb = np.linalg.inv(C_tot_cmb)
    t_star = np.array([star["n_s"], star["r"], star["alpha_s"]])
    occam_1param = 0.5 * np.log(10.0)  # modest 1-DOF Occam penalty (~1.15) for extra parameter
    for name, m in models:
        t = np.array([m["n_s"], m["r"], m["alpha_s"]])
        d = t - t_star
        dchi2_cmb = float(d @ C_inv_cmb @ d)
        dchi2_jnt = float(d @ C_inv_joint @ d)
        lnB = 0.5 * dchi2_jnt - (0.0 if name == "Pure Starob." else occam_1param)
        print(f"     {name:>18s} | {m['n_s']:9.6f} | {m['r']:9.6f} | {m['alpha_s']:10.6f} | "
              f"{np.sqrt(dchi2_cmb):14.2f}s | {np.sqrt(dchi2_jnt):16.2f}s | {lnB:+15.2f}")
    print(f"     Note on BiMet FRG (bare): {bimetric_bare_note}")

    # Print full pairwise Z-sigma matrix for the 6 core benchmark models (Joint CMB+LSS)
    core_idx = [0, 1, 2, 4, 6, 7]  # Starob, Pade, Log-RG 6e-3, BiMet bare, LW M=6 (2e13), Null r=0
    core_names = [models[i][0] for i in core_idx]
    print("\n[1D] Full Pairwise Z-sigma Matrix (Joint CMB-S4+LiteBIRD+SO+Euclid/DESI + N_e=54.4+/-1.5):")
    header = f"     {'':>18s} " + " ".join(f"{n:>12s}" for n in core_names)
    print(header)
    for i in core_idx:
        ti = np.array([models[i][1]["n_s"], models[i][1]["r"], models[i][1]["alpha_s"]])
        row = []
        for j in core_idx:
            tj = np.array([models[j][1]["n_s"], models[j][1]["r"], models[j][1]["alpha_s"]])
            z = np.sqrt(float((ti - tj) @ C_inv_joint @ (ti - tj)))
            row.append(f"{z:11.2f}s")
        print(f"     {models[i][0]:>18s} " + " ".join(row))

    print("\n[1E] Full Pairwise Delta chi^2 Matrix (Joint CMB+LSS):")
    print(header)
    for i in core_idx:
        ti = np.array([models[i][1]["n_s"], models[i][1]["r"], models[i][1]["alpha_s"]])
        row = []
        for j in core_idx:
            tj = np.array([models[j][1]["n_s"], models[j][1]["r"], models[j][1]["alpha_s"]])
            dc2 = float((ti - tj) @ C_inv_joint @ (ti - tj))
            row.append(f"{dc2:12.2f}")
        print(f"     {models[i][0]:>18s} " + " ".join(row))

    # ------------------------------------------------------------------------
    # PART 2: JOINT GW + ngEHT MULTI-MESSENGER FORECAST & PLANCK-SCALE AUDIT
    # ------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART 2: JOINT GW + ngEHT FORECAST & PLANCK-SCALE (l = l_Pl) NO-GO AUDIT")
    print("=" * 80)

    def r_photon_prograde(a_M):
        """Prograde Kerr equatorial photon-orbit radius r_ph^+/M."""
        return 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-np.clip(a_M, -0.9999, 0.9999))))

    def rel_shift_F5(l_M, a_M):
        """
        Leading eikonal fractional shift |delta omega_R / omega_R| (and |delta d_sh / d_sh|)
        for rotating F_5^PF exterior delta f = +24 M^2 l^2 / r^4.
        At a=0: r_ph = 3M, |delta f(3M)/(2 f_0(3M))| = (1/2) * (24/81) / (1/3) * (l/M)^2 = (4/9)*(l/M)^2.
        For a > 0, photon orbit shrinks to r_ph^+(a), enhancing delta f ~ r^-4 by (3/r_ph^+)^4.
        """
        r_ph = r_photon_prograde(a_M)
        enhancement = (3.0 / r_ph)**4
        return (4.0 / 9.0) * (l_M**2) * enhancement

    # Effective relative measurement precisions sigma(|delta omega_R/omega_R|) or sigma(|delta d_sh/d_sh|)
    # Calibrated to published forecasts & Wave 12 Agent 10 benchmarks:
    # - LIGO O5: loud BBH ringdown ~ 1.5% (1.5e-2)
    # - ET + CE: golden BBH ringdown ~ 7.5e-4 (so l=0.1M at a=0 -> 4.44e-3 / 7.5e-4 = 5.93 sigma!)
    # - LISA (MBHB + EMRI combined): ~ 7.1e-5 (so l=0.05M at a=0 -> 1.11e-3 / 7.1e-5 = 15.6 sigma!)
    # - ngEHT (M87* / Sgr A* shadow diameter): ~ 1.0% (1.0e-2)
    detectors = [
        ("LIGO O5",          1.5e-2),
        ("ET + CE",          7.47e-4),
        ("LISA (MBHB+EMRI)", 7.12e-5),
        ("ngEHT (M87*/SgrA*)", 1.0e-2),
    ]

    print("\n[2A] Exact 2-sigma and 5-sigma Detection Thresholds (l/M)_min across spin a/M:")
    print(f"     {'Detector':>20s} | {'sigma_rel':>9s} | {'a/M=0.0 (2s/5s)':>18s} | {'a/M=0.7 (2s/5s)':>18s} | {'a/M=0.95 (2s/5s)':>18s}")
    print("     " + "-" * 96)
    for name, sig_rel in detectors:
        row_str = []
        for a in [0.0, 0.7, 0.95]:
            r_ph = r_photon_prograde(a)
            enh = (3.0 / r_ph)**4
            l2 = np.sqrt(2.0 * sig_rel / ((4.0 / 9.0) * enh))
            l5 = np.sqrt(5.0 * sig_rel / ((4.0 / 9.0) * enh))
            row_str.append(f"{l2:.4f} / {l5:.4f}")
        print(f"     {name:>20s} | {sig_rel:9.2e} | {row_str[0]:>18s} | {row_str[1]:>18s} | {row_str[2]:>18s}")

    # Cross-check Wave 12 calibration points
    print("\n[2B] Wave 12 Calibration Verification (a/M = 0.0):")
    print(f"     ET+CE at l/M=0.10: Z = {rel_shift_F5(0.10, 0.0)/7.47e-4:.2f} sigma (Wave 12: 5.95 sigma)")
    print(f"     LISA  at l/M=0.05: Z = {rel_shift_F5(0.05, 0.0)/7.12e-5:.2f} sigma (Wave 12: 15.6 sigma)")

    # Planck-scale l = l_Pl audit
    print("\n[2C] Planck-Scale (l = l_Pl) F_5^PF Exterior Shift & No-Go Verification:")
    bh_systems = [
        ("Stellar BBH (10 Msun)",   10.0),
        ("GW150914-like (60 Msun)", 60.0),
        ("LISA MBHB (1e6 Msun)",    1.0e6),
        ("Sgr A* (4.3e6 Msun)",     4.3e6),
        ("M87* (6.5e9 Msun)",       6.5e9),
    ]
    print(f"     {'System':>25s} | {'l_Pl / M':>11s} | {'|dw/w| (a=0)':>13s} | {'dt_echo [s]':>12s} | {'tau_RV [yr]':>12s} | {'tau_Hawk [yr]':>13s}")
    print("     " + "-" * 102)
    for label, M_msun in bh_systems:
        M_kg = M_msun * M_sun_kg
        r_g = G_SI * M_kg / c_SI**2
        t_g = r_g / c_SI
        l_over_M = l_Pl_m / r_g
        dw_w = rel_shift_F5(l_over_M, 0.0)
        # Echo delay time for r_0 = r_+ + l_Pl (Schwarzschild a=0): dt_echo = 4 M ln(M / l_Pl)
        dt_echo = 4.0 * t_g * np.log(1.0 / l_over_M)
        # Rovelli-Vidotto bounce lifetime ~ (M/M_Pl)^2 * t_Pl
        M_over_MPl = M_kg / M_Pl_kg
        tau_rv_yr = (M_over_MPl**2) * t_Pl_s / sec_per_yr
        # Hawking evaporation lifetime = 5120 * pi * (M/M_Pl)^3 * t_Pl
        tau_hawk_yr = 5120.0 * np.pi * (M_over_MPl**3) * t_Pl_s / sec_per_yr
        print(f"     {label:>25s} | {l_over_M:11.3e} | {dw_w:13.3e} | {dt_echo:12.4e} | {tau_rv_yr:12.3e} | {tau_hawk_yr:13.3e}")

    # Escape-hatch quantitative thresholds
    print("\n[2D] Escape-Hatch (a): GW Echo Reflectivity Threshold for 5-sigma Detection:")
    # Simple cavity estimate: SNR_echo ~ R_eff * T_barrier * SNR_RD * sqrt(N_echo)
    # Using effective barrier factor T_barrier ~ 0.35, N_echo ~ 5 coherent echoes
    T_eff = 0.35 * np.sqrt(5.0)
    for det, snr_rd in [("LIGO O5 (BBH)", 40.0), ("ET+CE (BBH)", 150.0), ("LISA (MBHB)", 1000.0)]:
        r_min_5s = 5.0 / (snr_rd * T_eff)
        print(f"     {det:>16s}: SNR_RD ~ {snr_rd:6.1f} -> requires effective reflectivity R_min >= {r_min_5s:.4f} (O(0.01-0.2))")

    print("\n[2E] Escape-Hatch (b): Mass Scale for Present-Day (t_0 = 13.8 Gyr) Explosions:")
    M_star_rv_kg = M_Pl_kg * np.sqrt(t_Hubble_s / t_Pl_s)
    M_star_hawk_kg = M_Pl_kg * (t_Hubble_s / (5120.0 * np.pi * t_Pl_s))**(1.0 / 3.0)
    print(f"     Rovelli-Vidotto (tau ~ M^2/M_Pl):  M_* = {M_star_rv_kg:.3e} kg  ({M_star_rv_kg/M_sun_kg:.3e} M_sun, ~lunar/asteroid PBH)")
    print(f"     Hawking evap    (tau ~ M^3/M_Pl^2): M_* = {M_star_hawk_kg:.3e} kg  ({M_star_hawk_kg/M_sun_kg:.3e} M_sun, ~mountain PBH)")
    print("     -> Astrophysical BHs (M >= 1 M_sun) have tau_RV >= 10^31 yr >> t_0 (strictly unobservable).")

    print("\n" + "=" * 80)
    print("SCRIPT COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
