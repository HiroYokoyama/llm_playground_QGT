#!/usr/bin/env python3
"""
Wave 28 Track A9 — Observable 1b: Everpresent Lambda Deep Check
Tests TWO distinct variants:
  (A) Pure Sorkin Everpresent Lambda (<Lambda> = 0):
      rho_L(a) / rho_c0 = alpha_L * c_norm * xi(a) / sqrt(V_4(a))
      Across alpha_L in [0.01 .. 1.0] and tau_ln_v in [0.25, 1.0, 4.0]
      (5000 MC runs for the sweet-spot alpha_L = 0.35, 0.5, 0.7)
  (B) Hybrid (bare Lambda_0 + causal-set fluctuation):
      rho_L(a) / rho_c0 = Omega_L_fid + alpha_L * c_norm * xi(a) / sqrt(V_4(a))
      Tests the maximum allowed alpha_L before CMB/BBN/DESI DR2 rule it out!
"""
import json
import math
import numpy as np
from scipy.integrate import cumulative_trapezoid

import everpresent_lambda as el


def run_hybrid_or_pure(alpha_L, hybrid=False, tau_ln_v=1.0, n_mc=3000, seed=42, base=None):
    rng = np.random.default_rng(seed)
    a_grid = base["a_grid"]
    v4_base = base["v4"]
    ln_v4 = np.log(v4_base)
    c_norm = math.sqrt(math.pi / 210.0)

    mask_fast = (a_grid >= 1e-4)
    a_fast = np.unique(np.concatenate(([1e-9, 1e-7, 1e-5], a_grid[mask_fast][::10], [1.0])))
    ln_v4_fast = np.interp(a_fast, a_grid, ln_v4)
    sqrt_v4_fast = np.exp(0.5 * ln_v4_fast)

    d_ln_v = np.diff(ln_v4_fast)
    decay = np.exp(-np.abs(d_ln_v) / tau_ln_v)
    innov_std = np.sqrt(np.maximum(1.0 - decay**2, 0.0))

    a_star = 1.0 / (1.0 + el.Z_STAR)
    z_fast = 1.0 / a_fast - 1.0
    mask_cpl = (z_fast >= 0.0) & (z_fast <= 2.0)
    a_cpl = a_fast[mask_cpl]
    x_cpl = 1.0 - a_cpl

    n_valid = 0
    n_pass_bbn = 0
    n_pass_cmb_2s = 0
    n_pass_cmb_3s = 0
    n_pass_cmb_5s = 0
    n_pass_oml = 0
    n_pass_all_3s = 0
    n_pass_desi_2s = 0
    chi2_cmb_list = []

    om_base = el.OM_L_FID if hybrid else 0.0

    # Baseline LCDM offset check (so we report delta_chi2 relative to our LCDM baseline too!)
    l_A_0, R_0 = base["l_A"], base["R"]

    dchi2_list = []
    for _ in range(n_mc):
        xi = np.empty_like(a_fast)
        xi[0] = rng.standard_normal()
        eps = rng.standard_normal(len(a_fast) - 1)
        for k in range(len(a_fast) - 1):
            xi[k + 1] = decay[k] * xi[k] + innov_std[k] * eps[k]

        rho_fluct = alpha_L * c_norm * xi / sqrt_v4_fast
        rho_L = om_base + rho_fluct
        E2 = el.OM_M_FID * a_fast**(-3) + el.OM_R_FID * a_fast**(-4) + rho_L
        if np.any(E2 <= 0.0):
            continue
        n_valid += 1
        E = np.sqrt(E2)

        oml_bbn = float(rho_L[0] / E2[0])
        oml_0 = float(rho_L[-1] / E2[-1])
        pass_bbn = abs(oml_bbn) < el.BBN_OMEGA_MAX_2SIG
        pass_oml = (0.65 <= oml_0 <= 0.72)
        if pass_bbn:
            n_pass_bbn += 1
        if pass_oml:
            n_pass_oml += 1

        chi_all = cumulative_trapezoid(1.0 / (a_fast**2 * E), a_fast, initial=0.0)
        chi_star = float(np.interp(a_star, a_fast, chi_all))
        D_M_star = (el.C_KM_S / el.H0_FID) * (float(chi_all[-1]) - chi_star)
        l_A = math.pi * D_M_star / el.R_S_FID
        R = math.sqrt(el.OM_M_FID) * (float(chi_all[-1]) - chi_star)

        # Shift relative to our exact numerical LCDM baseline to remove tiny integration offset in l_A
        dl_A = l_A - l_A_0
        dR = R - R_0
        d_vec = np.array([dl_A, dR])
        dchi2 = float(d_vec @ el.INV_COV_CMB @ d_vec)
        dchi2_list.append(dchi2)

        if dchi2 < 6.18:
            n_pass_cmb_2s += 1
        if dchi2 < 11.83:
            n_pass_cmb_3s += 1
        if dchi2 < 28.74:  # 2D 5-sigma
            n_pass_cmb_5s += 1

        # CPL check
        rho_cpl = rho_L[mask_cpl]
        drho_dlna = np.gradient(rho_cpl, np.log(a_cpl))
        good = np.abs(rho_cpl) > 0.05 * max(np.max(np.abs(rho_cpl)), 1e-12)
        pass_desi = False
        if np.sum(good) >= 5:
            w_eff = np.clip(-1.0 - drho_dlna[good] / (3.0 * rho_cpl[good]), -5.0, 5.0)
            A_mat = np.column_stack([np.ones(np.sum(good)), x_cpl[good]])
            coef, *_ = np.linalg.lstsq(A_mat, w_eff, rcond=None)
            d_desi = np.array([float(coef[0]) - el.DESI_W0, float(coef[1]) - el.DESI_WA])
            if float(d_desi @ el.INV_COV_DESI @ d_desi) < 6.18:
                pass_desi = True
                n_pass_desi_2s += 1

        if pass_bbn and pass_oml and (dchi2 < 11.83) and pass_desi:
            n_pass_all_3s += 1

    arr = np.array(dchi2_list) if dchi2_list else np.array([])
    return {
        "mode": "hybrid" if hybrid else "pure_sorkin",
        "alpha_L": alpha_L,
        "tau_ln_v": tau_ln_v,
        "n_mc": n_mc,
        "valid_frac": round(n_valid / n_mc, 4),
        "pass_bbn": round(n_pass_bbn / n_mc, 4),
        "pass_oml_0": round(n_pass_oml / n_mc, 4),
        "pass_cmb_3sig": round(n_pass_cmb_3s / n_mc, 4),
        "pass_cmb_5sig": round(n_pass_cmb_5s / n_mc, 4),
        "pass_desi_2sig": round(n_pass_desi_2s / n_mc, 4),
        "pass_ALL": round(n_pass_all_3s / n_mc, 5),
        "min_dchi2_cmb": round(float(np.min(arr)), 2) if len(arr) else None,
        "med_dchi2_cmb": round(float(np.median(arr)), 2) if len(arr) else None,
        "med_sigma_cmb": round(math.sqrt(float(np.median(arr))), 2) if len(arr) else None,
    }


def main():
    base = el.compute_lcdm_baseline()
    pure_res = []
    print("=== (A) PURE SORKIN EVERPRESENT LAMBDA (<Lambda> = 0, relative dchi2 to LCDM) ===")
    for tau in [0.5, 1.0, 2.0]:
        for a in [0.1, 0.25, 0.4, 0.6]:
            r = run_hybrid_or_pure(a, hybrid=False, tau_ln_v=tau, n_mc=3000, seed=700 + int(tau*10 + a*100), base=base)
            pure_res.append(r)
            print(
                f"tau={tau:.1f} a_L={a:.2f} | valid={r['valid_frac']:.3f} | BBN={r['pass_bbn']:.3f} | "
                f"OmL0={r['pass_oml_0']:.3f} | CMB3s={r['pass_cmb_3sig']:.4f} | CMB5s={r['pass_cmb_5sig']:.4f} | "
                f"min_dchi2={r['min_dchi2_cmb']} | med_sig={r['med_sigma_cmb']} | ALL={r['pass_ALL']:.5f}"
            )

    hybrid_res = []
    print("\n=== (B) HYBRID (bare Lambda_0 + fluctuation) ===")
    for a in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]:
        r = run_hybrid_or_pure(a, hybrid=True, tau_ln_v=1.0, n_mc=2000, seed=900 + int(a * 10000), base=base)
        hybrid_res.append(r)
        print(
            f"a_L={a:6.4f} | BBN={r['pass_bbn']:.3f} | CMB3s={r['pass_cmb_3sig']:.4f} | "
            f"CMB5s={r['pass_cmb_5sig']:.4f} | med_dchi2={r['med_dchi2_cmb']} | med_sig={r['med_sigma_cmb']}"
        )

    out_dir = "/working_dir/c_2f4c7ac2c98493b2"
    with open(f"{out_dir}/everpresent_lambda_deep.json", "w") as f:
        json.dump({"pure_sorkin": pure_res, "hybrid": hybrid_res}, f, indent=2)
    print(f"\nSaved {out_dir}/everpresent_lambda_deep.json")


if __name__ == "__main__":
    main()
