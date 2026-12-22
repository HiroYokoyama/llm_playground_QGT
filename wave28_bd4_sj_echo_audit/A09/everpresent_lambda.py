#!/usr/bin/env python3
"""
Wave 28 Track A9 — Observable 1: Everpresent Lambda (Sorkin Causal-Set Fluctuation)
Model: delta_Lambda(t) = +/- alpha_L / sqrt(V_4(t)) * xi(t)
Simulates stochastic dark-energy evolution H(z), w_eff(z), CPL (w0, wa), sigma_8,
and tests against:
  - Planck 2018 CMB distance priors (l_A, R, theta_*, Chen/Huang/Wang 2019)
  - BBN energy-density bound |Omega_Lambda(z_BBN)| < 0.045 (95% CL)
  - DESI DR2 (2025, arXiv:2503.14738) BAO + CMB constraints on (w0, wa) and LambdaCDM
"""
import json
import math
import csv
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid

# Physical & fiducial cosmological constants (Planck 2018 TT,TE,EE+lowE+lensing)
C_KM_S = 299792.458
H0_FID = 67.36          # km/s/Mpc
OM_B_H2 = 0.02237
OM_C_H2 = 0.1200
OM_M_FID = (OM_B_H2 + OM_C_H2) / (H0_FID / 100.0)**2  # ~0.3153
OM_R_H2 = 4.183e-5      # photons + 3.044 massless neutrinos (T_CMB = 2.7255 K)
OM_R_FID = OM_R_H2 / (H0_FID / 100.0)**2              # ~9.22e-5
OM_L_FID = 1.0 - OM_M_FID - OM_R_FID
Z_STAR = 1089.92        # recombination redshift

# Planck 2018 CMB distance priors (Chen, Huang & Wang 2019, JCAP 02 (2019) 048)
L_A_OBS, L_A_ERR = 301.471, 0.090
R_OBS, R_ERR = 1.7502, 0.0046
THETA_OBS, THETA_ERR = 0.0104092, 0.0000031  # rad

# Correlation matrix for (l_A, R) from Chen, Huang & Wang 2019 (~0.46)
RHO_LA_R = 0.46
COV_CMB = np.array([
    [L_A_ERR**2, RHO_LA_R * L_A_ERR * R_ERR],
    [RHO_LA_R * L_A_ERR * R_ERR, R_ERR**2],
])
INV_COV_CMB = np.linalg.inv(COV_CMB)

# Sound horizon at drag/recombination (fiducial LCDM, Mpc)
# Using Hu & Sugiyama (1996) / exact integral for consistency check
def sound_horizon_mpc(h, om_b_h2, om_m_h2, z_star=Z_STAR):
    om_g_h2 = 2.469e-5 * (2.7255 / 2.725)**4
    z_grid = np.geomspace(z_star, 1e8, 2000)
    a_grid = 1.0 / (1.0 + z_grid)
    om_r_h2 = OM_R_H2
    E_h = np.sqrt(om_m_h2 * (1.0 + z_grid)**3 + om_r_h2 * (1.0 + z_grid)**4)
    R_b = 31500.0 * om_b_h2 * (2.7255 / 2.7)**(-4) * a_grid
    c_s = C_KM_S / np.sqrt(3.0 * (1.0 + R_b))  # km/s
    # r_s = int_{z_star}^inf c_s(z) / (100 * E_h(z)) dz
    integrand = c_s / (100.0 * E_h)
    return float(np.trapezoid(integrand, z_grid))

R_S_FID = sound_horizon_mpc(H0_FID / 100.0, OM_B_H2, OM_B_H2 + OM_C_H2)

# BBN constraint (Delta N_eff < 0.30 at 95% CL -> |Omega_DE(z_BBN)| < 0.045)
BBN_OMEGA_MAX_2SIG = 0.045

# DESI DR2 (2025, arXiv:2503.14738) BAO + CMB constraints
# Reported w0, wa (DESI DR2 BAO + CMB): w0 = -0.42 +/- 0.21, wa = -1.75 +/- 0.58
DESI_W0, DESI_W0_ERR = -0.42, 0.21
DESI_WA, DESI_WA_ERR = -1.75, 0.58
# Strong anti-correlation between w0 and wa in CPL fits (~ -0.90)
RHO_W0_WA = -0.90
COV_DESI = np.array([
    [DESI_W0_ERR**2, RHO_W0_WA * DESI_W0_ERR * DESI_WA_ERR],
    [RHO_W0_WA * DESI_W0_ERR * DESI_WA_ERR, DESI_WA_ERR**2],
])
INV_COV_DESI = np.linalg.inv(COV_DESI)

# Also compare against standard LCDM (w0 = -1, wa = 0) with DESI+CMB error ellipse
# and DESI DR2 + CMB + Pantheon+ (approx w0 = -0.838 +/- 0.055, wa = -0.62 +/- 0.21)
DESI_PP_W0, DESI_PP_W0_ERR = -0.838, 0.055
DESI_PP_WA, DESI_PP_WA_ERR = -0.62, 0.21


def compute_exact_causal_past_v4(a_grid, E_grid):
    """
    Compute the dimensionless causal-past 4-volume V_4(a) * H0^4 in flat FLRW:
      chi(a) = int_0^a da' / (a'^2 E(a'))
      V_4(a) = (4*pi/3) int_0^a da' [a'^2 / E(a')] * (chi(a) - chi(a'))^3
    Uses exact analytical seed for a < a_grid[0] (radiation domination).
    """
    # For RD: E(a) = sqrt(om_r) / a^2 -> chi(a) = a / sqrt(om_r)
    # V_4(a) = (4*pi/3) int_0^a da' (a'^4/sqrt(om_r)) * ((a - a')/sqrt(om_r))^3
    #        = (4*pi/3) * (1/om_r^2) * a^8 * B(5,4) = (4*pi/3) * (4!*3!/8!) * a^8 / om_r^2
    #        = (4*pi/3) * (1/280) * a^8 / om_r^2 = (pi/210) * a^8 / om_r^2
    n = len(a_grid)
    integrand_chi = 1.0 / (a_grid**2 * E_grid)
    chi_0 = a_grid[0] / math.sqrt(OM_R_FID)
    chi = chi_0 + cumulative_trapezoid(integrand_chi, a_grid, initial=0.0)

    # Expand (chi - chi')^3 = chi^3 - 3 chi^2 chi' + 3 chi chi'^2 - chi'^3
    # for O(n) vectorized computation instead of O(n^2)!
    w = a_grid**2 / E_grid
    I0 = cumulative_trapezoid(w, a_grid, initial=0.0)
    I1 = cumulative_trapezoid(w * chi, a_grid, initial=0.0)
    I2 = cumulative_trapezoid(w * chi**2, a_grid, initial=0.0)
    I3 = cumulative_trapezoid(w * chi**3, a_grid, initial=0.0)

    v4_seed = (math.pi / 210.0) * (a_grid[0]**8) / (OM_R_FID**2)
    v4 = v4_seed + (4.0 * math.pi / 3.0) * (
        chi**3 * I0 - 3.0 * chi**2 * I1 + 3.0 * chi * I2 - I3
    )
    return np.maximum(v4, 1e-300), chi


def compute_lcdm_baseline():
    z_grid = np.concatenate(([0.0], np.geomspace(1e-4, 1e9, 4000)))
    a_grid = 1.0 / (1.0 + z_grid[::-1])  # ascending a
    E_grid = np.sqrt(OM_M_FID * a_grid**(-3) + OM_R_FID * a_grid**(-4) + OM_L_FID)
    v4, chi = compute_exact_causal_past_v4(a_grid, E_grid)

    # Interpolate chi(z_star)
    a_star = 1.0 / (1.0 + Z_STAR)
    chi_star = float(np.interp(a_star, a_grid, chi))
    chi_0 = float(chi[-1])
    D_M_star = (C_KM_S / H0_FID) * (chi_0 - chi_star)  # Mpc

    l_A = math.pi * D_M_star / R_S_FID
    R = math.sqrt(OM_M_FID) * (chi_0 - chi_star)
    theta_star = R_S_FID / D_M_star

    # Linear growth factor D(a) for LCDM
    ln_a = np.log(a_grid)
    idx_start = np.searchsorted(a_grid, 1e-3)
    ln_a_sub = ln_a[idx_start:]
    E_sub = E_grid[idx_start:]
    dlnE_dlna = np.gradient(np.log(E_sub), ln_a_sub)
    Om_m_sub = OM_M_FID * a_grid[idx_start:]**(-3) / E_sub**2

    def growth_ode(x, y):
        dE = float(np.interp(x, ln_a_sub, dlnE_dlna))
        Om = float(np.interp(x, ln_a_sub, Om_m_sub))
        return [y[1], -(2.0 + dE) * y[1] + 1.5 * Om * y[0]]

    sol = solve_ivp(growth_ode, [ln_a_sub[0], 0.0], [a_grid[idx_start], a_grid[idx_start]],
                    method="RK45", rtol=1e-7, atol=1e-9)
    D_0_lcdm = float(sol.y[0, -1])

    return {
        "a_grid": a_grid, "E_grid": E_grid, "v4": v4, "chi": chi,
        "l_A": l_A, "R": R, "theta_star": theta_star, "r_s": R_S_FID,
        "D_M_star": D_M_star, "D_0_lcdm": D_0_lcdm,
    }


def simulate_everpresent_ensemble(alpha_L, n_mc=3000, tau_ln_v=1.0, seed=42, base=None):
    """
    Simulate Everpresent Lambda (Sorkin's causal-set fluctuation):
      rho_Lambda(a) / rho_c0 = (alpha_L * sqrt(3)) / sqrt(V_4(a) * H0^4) * xi(a)
    where xi(a) is an Ornstein-Uhlenbeck process in ln(V_4) with:
      E[xi] = 0, Var[xi] = 1, Corr[xi(t1), xi(t2)] = exp(-|ln V_4(t1) - ln V_4(t2)| / tau_ln_v)

    Normalization check: in RD, sqrt(V_4) = sqrt(pi/210) * a^4 / om_r ->
      1/sqrt(V_4) = sqrt(210/pi) * om_r * a^{-4} ~ 8.18 * E(a)^2
    To match the standard Sorkin convention where rms(Omega_Lambda) ~ alpha_L:
      we normalize rho_Lambda(a) / rho_c0 = alpha_L * c_norm * xi(a) / sqrt(V_4(a))
    where c_norm = sqrt(pi / 210) in RD so that rms(Omega_Lambda(z_BBN)) == alpha_L exactly,
    and in MD/DE rms(Omega_Lambda) scales by sqrt(V_4_RD / V_4) ~ O(1).
    """
    rng = np.random.default_rng(seed)
    a_grid = base["a_grid"]
    E_base = base["E_grid"]
    v4_base = base["v4"]
    ln_v4 = np.log(v4_base)
    c_norm = math.sqrt(math.pi / 210.0)

    # Downsample to a fast evaluation grid for MC (still very accurate from z=1e9 to z=0)
    mask_fast = (a_grid >= 1e-4)
    a_fast = np.concatenate(([1e-9, 1e-7, 1e-5], a_grid[mask_fast][::10], [1.0]))
    a_fast = np.unique(a_fast)
    E_fast_base = np.interp(a_fast, a_grid, E_base)
    ln_v4_fast = np.interp(a_fast, a_grid, ln_v4)
    sqrt_v4_fast = np.exp(0.5 * ln_v4_fast)

    # Compute exact OU correlation increments
    d_ln_v = np.diff(ln_v4_fast)
    decay = np.exp(-np.abs(d_ln_v) / tau_ln_v)
    innov_std = np.sqrt(np.maximum(1.0 - decay**2, 0.0))

    # Precompute indices
    a_star = 1.0 / (1.0 + Z_STAR)
    z_fast = 1.0 / a_fast - 1.0
    mask_cpl = (z_fast >= 0.0) & (z_fast <= 2.0)
    a_cpl = a_fast[mask_cpl]
    x_cpl = 1.0 - a_cpl

    # Growth ODE grid
    mask_g = (a_fast >= 1e-3)
    ln_a_g = np.log(a_fast[mask_g])

    n_valid = 0
    n_pass_bbn = 0
    n_pass_cmb_2s = 0
    n_pass_cmb_3s = 0
    n_pass_desi_2s = 0
    n_pass_all_3s = 0
    n_pass_oml_late = 0

    chi2_cmb_list = []
    chi2_desi_list = []
    w0_list, wa_list = [], []
    oml0_list, oml_bbn_list = [], []
    sig8_ratio_list = []
    H0_eff_list = []

    for i in range(n_mc):
        # Generate OU process xi(a)
        xi = np.empty_like(a_fast)
        xi[0] = rng.standard_normal()
        eps = rng.standard_normal(len(a_fast) - 1)
        for k in range(len(a_fast) - 1):
            xi[k + 1] = decay[k] * xi[k] + innov_std[k] * eps[k]

        # Stochastic Lambda density in units of rho_c0
        rho_L = alpha_L * c_norm * xi / sqrt_v4_fast
        # Add to matter + radiation
        E2 = OM_M_FID * a_fast**(-3) + OM_R_FID * a_fast**(-4) + rho_L

        # Reject unphysical crunch / negative H^2 universes
        if np.any(E2 <= 0.0):
            continue
        n_valid += 1
        E = np.sqrt(E2)

        # Effective H0/H0_fid = E(a=1)
        h_ratio = float(E[-1])
        H0_eff = H0_FID * h_ratio
        H0_eff_list.append(H0_eff)

        # Omega_Lambda at BBN (a = 1e-9) and today (a = 1)
        oml_bbn = float(rho_L[0] / E2[0])
        oml_0 = float(rho_L[-1] / E2[-1])
        oml_bbn_list.append(oml_bbn)
        oml0_list.append(oml_0)

        pass_bbn = abs(oml_bbn) < BBN_OMEGA_MAX_2SIG
        if pass_bbn:
            n_pass_bbn += 1
        if 0.65 <= oml_0 <= 0.72:
            n_pass_oml_late += 1

        # CMB distance priors (comoving distance from a_star to a=1)
        integrand_chi = 1.0 / (a_fast**2 * E)
        chi_all = cumulative_trapezoid(integrand_chi, a_fast, initial=0.0)
        chi_star = float(np.interp(a_star, a_fast, chi_all))
        chi_0 = float(chi_all[-1])
        D_M_star = (C_KM_S / H0_FID) * (chi_0 - chi_star)

        l_A = math.pi * D_M_star / R_S_FID
        R = math.sqrt(OM_M_FID) * (chi_0 - chi_star)

        d_cmb = np.array([l_A - L_A_OBS, R - R_OBS])
        chi2_cmb = float(d_cmb @ INV_COV_CMB @ d_cmb)
        chi2_cmb_list.append(chi2_cmb)

        pass_cmb_2s = chi2_cmb < 6.18   # 2D 95.4% CL
        pass_cmb_3s = chi2_cmb < 11.83  # 2D 99.7% CL
        if pass_cmb_2s:
            n_pass_cmb_2s += 1
        if pass_cmb_3s:
            n_pass_cmb_3s += 1

        # Effective w(a) = -1 - (1/3) * d ln|rho_L| / d ln a (using signed continuity equation)
        # Note: if rho_L crosses 0, w_eff diverges -> use CPL fit directly on rho_L(a)/rho_L(1)
        # Or standard integral definition: p_L = -rho_L - (a/3) d(rho_L)/da -> w = p_L / rho_L
        drho_dlna = np.gradient(rho_L[mask_cpl], np.log(a_cpl))
        rho_cpl = rho_L[mask_cpl]
        # Avoid division by zero at sign crossings (smooth mask for CPL fit)
        good = np.abs(rho_cpl) > 0.05 * np.max(np.abs(rho_cpl))
        if np.sum(good) >= 5:
            w_eff = -1.0 - drho_dlna[good] / (3.0 * rho_cpl[good])
            w_eff = np.clip(w_eff, -5.0, 5.0)
            A_mat = np.column_stack([np.ones(np.sum(good)), x_cpl[good]])
            coef, *_ = np.linalg.lstsq(A_mat, w_eff, rcond=None)
            w0, wa = float(coef[0]), float(coef[1])
        else:
            w0, wa = np.nan, np.nan

        if not (np.isnan(w0) or np.isnan(wa)):
            w0_list.append(w0)
            wa_list.append(wa)
            d_desi = np.array([w0 - DESI_W0, wa - DESI_WA])
            chi2_desi = float(d_desi @ INV_COV_DESI @ d_desi)
            chi2_desi_list.append(chi2_desi)
            pass_desi_2s = chi2_desi < 6.18
            if pass_desi_2s:
                n_pass_desi_2s += 1
        else:
            pass_desi_2s = False

        if pass_bbn and pass_cmb_3s and pass_desi_2s and (0.65 <= oml_0 <= 0.72):
            n_pass_all_3s += 1

        # Quick linear growth estimate (only first 500 valid to keep runtime snappy)
        if len(sig8_ratio_list) < 500:
            E_g = E[mask_g]
            dlnE = np.gradient(np.log(E_g), ln_a_g)
            Om_g = OM_M_FID * a_fast[mask_g]**(-3) / E_g**2
            # RK2 fast integrator for growth ODE
            D_val, Dp_val = a_fast[mask_g][0], a_fast[mask_g][0]
            for j in range(len(ln_a_g) - 1):
                h_step = ln_a_g[j + 1] - ln_a_g[j]
                d1 = Dp_val
                d2 = -(2.0 + dlnE[j]) * Dp_val + 1.5 * Om_g[j] * D_val
                D_val += h_step * d1
                Dp_val += h_step * d2
            sig8_ratio_list.append(D_val / base["D_0_lcdm"])

    def pct(x):
        return float(np.median(x)) if len(x) else None

    chi2_cmb_arr = np.array(chi2_cmb_list)
    min_chi2_cmb = float(np.min(chi2_cmb_arr)) if len(chi2_cmb_arr) else None
    med_chi2_cmb = float(np.median(chi2_cmb_arr)) if len(chi2_cmb_arr) else None
    # Convert 2-dof chi2 to Gaussian sigma equivalent via sqrt(chi2) approximation (upper bound)
    med_sigma_cmb = math.sqrt(med_chi2_cmb) if med_chi2_cmb is not None else None

    return {
        "alpha_L": alpha_L,
        "tau_ln_v": tau_ln_v,
        "n_mc": n_mc,
        "n_valid": n_valid,
        "valid_frac": round(n_valid / n_mc, 4),
        "pass_bbn_frac": round(n_pass_bbn / n_mc, 4),
        "pass_cmb_2sig_frac": round(n_pass_cmb_2s / n_mc, 4),
        "pass_cmb_3sig_frac": round(n_pass_cmb_3s / n_mc, 4),
        "pass_desi_2sig_frac": round(n_pass_desi_2s / n_mc, 4),
        "pass_oml_late_frac": round(n_pass_oml_late / n_mc, 4),
        "pass_ALL_frac": round(n_pass_all_3s / n_mc, 5),
        "min_chi2_cmb": round(min_chi2_cmb, 2) if min_chi2_cmb is not None else None,
        "med_chi2_cmb": round(med_chi2_cmb, 2) if med_chi2_cmb is not None else None,
        "med_sigma_cmb": round(med_sigma_cmb, 2) if med_sigma_cmb is not None else None,
        "med_oml_0": round(pct(oml0_list), 4) if oml0_list else None,
        "std_oml_bbn": round(float(np.std(oml_bbn_list)), 4) if oml_bbn_list else None,
        "med_w0": round(pct(w0_list), 3) if w0_list else None,
        "med_wa": round(pct(wa_list), 3) if wa_list else None,
        "med_H0_eff": round(pct(H0_eff_list), 2) if H0_eff_list else None,
        "med_sig8_ratio": round(pct(sig8_ratio_list), 4) if sig8_ratio_list else None,
        "std_sig8_ratio": round(float(np.std(sig8_ratio_list)), 4) if sig8_ratio_list else None,
    }


def main():
    base = compute_lcdm_baseline()
    print("=== LCDM Baseline ===")
    print(f"r_s(z_*)   = {base['r_s']:.3f} Mpc")
    print(f"D_M(z_*)   = {base['D_M_star']:.2f} Mpc")
    print(f"l_A        = {base['l_A']:.3f}  (Planck 2018: {L_A_OBS} +/- {L_A_ERR})")
    print(f"R          = {base['R']:.4f}   (Planck 2018: {R_OBS} +/- {R_ERR})")
    print(f"theta_*    = {base['theta_star']:.7f} (Planck 2018: {THETA_OBS} +/- {THETA_ERR})")

    alphas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    results = []
    print("\n=== Everpresent Lambda MC Sweep (n_mc=2000 per alpha_L, tau_ln_v=1.0) ===")
    for a in alphas:
        res = simulate_everpresent_ensemble(a, n_mc=2000, tau_ln_v=1.0, seed=100 + int(a * 1000), base=base)
        results.append(res)
        print(
            f"alpha_L={a:5.3f} | valid={res['valid_frac']:.3f} | "
            f"BBN={res['pass_bbn_frac']:.3f} | CMB(3s)={res['pass_cmb_3sig_frac']:.3f} "
            f"(med chi2={res['med_chi2_cmb']}) | OmL0 in [.65,.72]={res['pass_oml_late_frac']:.3f} | "
            f"DESI(2s)={res['pass_desi_2sig_frac']:.3f} | ALL={res['pass_ALL_frac']:.5f} | "
            f"sig8/LCDM={res['med_sig8_ratio']} +/- {res['std_sig8_ratio']}"
        )

    out_dir = "/working_dir/c_2f4c7ac2c98493b2"
    output = {
        "lcdm_baseline": {
            "H0_fid": H0_FID, "OM_M_fid": round(OM_M_FID, 5), "OM_L_fid": round(OM_L_FID, 5),
            "r_s_Mpc": round(base["r_s"], 3), "D_M_star_Mpc": round(base["D_M_star"], 2),
            "l_A": round(base["l_A"], 3), "R": round(base["R"], 4),
            "theta_star": round(base["theta_star"], 7),
        },
        "constraints": {
            "Planck2018_l_A": [L_A_OBS, L_A_ERR],
            "Planck2018_R": [R_OBS, R_ERR],
            "BBN_OmL_max_2sig": BBN_OMEGA_MAX_2SIG,
            "DESI_DR2_CMB_w0": [DESI_W0, DESI_W0_ERR],
            "DESI_DR2_CMB_wa": [DESI_WA, DESI_WA_ERR],
            "DESI_DR2_CMB_PP_w0": [DESI_PP_W0, DESI_PP_W0_ERR],
            "DESI_DR2_CMB_PP_wa": [DESI_PP_WA, DESI_PP_WA_ERR],
        },
        "sweep_results": results,
    }
    with open(f"{out_dir}/everpresent_lambda_results.json", "w") as f:
        json.dump(output, f, indent=2)

    with open(f"{out_dir}/everpresent_lambda_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved JSON and CSV to {out_dir}/everpresent_lambda_*")


if __name__ == "__main__":
    main()
