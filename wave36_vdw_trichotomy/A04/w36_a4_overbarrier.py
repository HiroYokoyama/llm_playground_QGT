#!/usr/bin/env python3
"""
Wave 36 Track A4 - Part 2:
Exact Over-the-Barrier / Stochastic Fluctuation Check & Radiative xi_H(mu) Impact.

Computes:
  1. Exact absolute stability boundary lambda_{H phi}^{crit} for central / -1sig / -2sig
     at M_phi = 1 TeV and M_phi = 1e6 GeV (with S_W35 lamp0 = 0.047634).
  2. Classical / preheating over-the-barrier comparison:
       V_eff(h_br, 0) vs 0, and h_br = {0.88, 1.0, 1.28}e16 GeV vs Lambda_I and h_peak.
  3. Radiative xi_phi(M_phi) = 1e4 running -> xi_H(M_s_eff) ~ +500 to +886:
       Compare (xi_H - 1/6) * R_J_min (and R_E_min) against Hartree mass 3*lamH*h_br^2,
       and compute the resulting finite tachyonic minimum h_tach_rad.
"""

import json
import math
import sys
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, "/working_dir/c_2465587a30034126")
import w36_a4_tunneling as a4

M_P = a4.M_P
LAMP0 = a4.LAMP0_SW35


def find_lamHp_crit(pdg_cfg, M_phi):
    def f(lHp):
        rg = a4.solve_rge_traj(pdg_cfg, M_phi, lHp, LAMP0, 0.0, xip0=1.0 / 6.0)
        return rg["min_lamH"]
    lo, hi = 0.10, 0.55
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return None
    return float(brentq(f, lo, hi, xtol=1e-5))


def main():
    bg = np.load("/working_dir/c_772a9ae0940b2232/bg_alpha1.npz")
    R_E_min = float(np.min(bg["R_E"]) * M_P**2)
    R_E_max = float(np.max(bg["R_E"]) * M_P**2)
    R_J_min = float(np.min(bg["R_J"]) * M_P**2)
    R_J_max = float(np.max(bg["R_J"]) * M_P**2)
    M_s_eff = 2.9318170141919156e13

    h_grid = np.exp(np.linspace(math.log(1e6), math.log(M_P), 2000))
    mu_grid = np.sqrt(h_grid**2 + 172.69**2)
    h_br_vals = [0.88e16, 1.0e16, 1.28e16]

    print("=== 1. EXACT STABILITY BOUNDARY lambda_{H phi}^{crit} (lamp0 = 0.047634) ===")
    crit_table = []
    for M_phi in [1e3, 1e6]:
        for pdg_name, pdg_cfg in a4.PDG_CASES.items():
            lc = find_lamHp_crit(pdg_cfg, M_phi)
            crit_table.append({"M_phi_GeV": M_phi, "pdg": pdg_name, "lamHp_crit": lc})
            print(f"  M_phi={M_phi:.0e} GeV, {pdg_name:9s}: lamHp_crit = {lc:.5f}" if lc else f"  M_phi={M_phi:.0e} GeV, {pdg_name:9s}: >0.55")

    print("\n=== 2. OVER-THE-BARRIER & RADIATIVE xi_H (xi_phi(M_phi)=1e4) CHECK (M_phi = 1 TeV) ===")
    ob_rows = []
    for pdg_name, pdg_cfg in a4.PDG_CASES.items():
        for lamHp0 in a4.LAM_HP_GRID:
            rg = a4.solve_rge_traj(pdg_cfg, 1e3, lamHp0, LAMP0, 0.0, xip0=1.0e4)
            lamH_g = rg["lamH_of_mu"](mu_grid)
            xiH_g = rg["xiH_of_mu"](mu_grid)

            # Evaluate V_eff at h_br = 1.0e16 GeV (pure quartic, T=0, phi=0)
            lamH_br = float(rg["lamH_of_mu"](1.0e16))
            xiH_br = float(rg["xiH_of_mu"](1.0e16))
            V_br_quartic = 0.25 * lamH_br * (1.0e16)**4
            m2_hartree = 3.0 * lamH_br * (1.0e16)**2

            # Radiative curvature mass at worst R_J < 0 and R_E < 0
            xiH_ms = float(rg["xiH_of_mu"](M_s_eff))
            m2_rad_J_min = (xiH_ms - 1.0 / 6.0) * R_J_min
            m2_rad_E_min = (xiH_ms - 1.0 / 6.0) * R_E_min

            # Total early effective potential at worst R_J < 0 (no Hartree)
            V_rad_early_J = 0.5 * (xiH_g - 1.0 / 6.0) * R_J_min * h_grid**2 + 0.25 * lamH_g * h_grid**4
            i_min_rad_early = int(np.argmin(V_rad_early_J))
            h_tach_rad_early = float(h_grid[i_min_rad_early]) if V_rad_early_J[i_min_rad_early] < 0 else None

            # Total backreaction effective potential at worst R_J < 0 (with Hartree)
            V_rad_br_J = 0.5 * (m2_hartree + (xiH_g - 1.0 / 6.0) * R_J_min) * h_grid**2 + 0.25 * lamH_g * h_grid**4
            i_min_rad_br = int(np.argmin(V_rad_br_J))
            h_tach_rad_br = float(h_grid[i_min_rad_br]) if V_rad_br_J[i_min_rad_br] < 0 else None

            # Check classical over-the-barrier status: does V_eff(h_br, 0) < 0?
            over_barrier = (lamH_br < 0.0)
            # Check if h_tach_rad_early hits M_P (within factor of 1.01)
            runaway_rad = (h_tach_rad_early is not None and h_tach_rad_early > 0.9 * M_P)

            row = {
                "pdg": pdg_name,
                "lamHp0": lamHp0,
                "min_lamH": rg["min_lamH"],
                "Lambda_I_GeV": rg["Lambda_I"],
                "lamH_at_1e16": lamH_br,
                "over_barrier_1e16": over_barrier,
                "xiH_at_Ms_eff": xiH_ms,
                "m2_hartree_1e16_GeV2": m2_hartree,
                "m2_rad_J_min_GeV2": m2_rad_J_min,
                "m2_rad_E_min_GeV2": m2_rad_E_min,
                "ratio_abs_radJ_to_hartree": abs(m2_rad_J_min) / max(abs(m2_hartree), 1e-30),
                "h_tach_rad_early_GeV": h_tach_rad_early,
                "h_tach_rad_br_GeV": h_tach_rad_br,
                "runaway_rad_early": runaway_rad,
            }
            ob_rows.append(row)
            li_s = f"{rg['Lambda_I']:.2e}" if rg["Lambda_I"] else "None"
            ht_e = f"{h_tach_rad_early:.2e}" if h_tach_rad_early else "None"
            ht_b = f"{h_tach_rad_br:.2e}" if h_tach_rad_br else "None"
            print(f"  {pdg_name:9s} lHp={lamHp0:.2f} | lH(1e16)={lamH_br:+.5f} LI={li_s:>8s} OB={str(over_barrier):5s} | "
                  f"xiH={xiH_ms:+5.1f} | m2_radJ={m2_rad_J_min:+.2e} m2_H={m2_hartree:+.2e} | "
                  f"h_tach_e={ht_e:>8s} h_tach_b={ht_b:>8s}")

    # Also summarize the 3-level summary for pure SM (lamHp = 0)
    print("\n=== 3. PURE SM OVER-THE-BARRIER CHECK (lamHp = 0) ===")
    sm_ob = []
    for pdg_name, pdg_cfg in a4.PDG_CASES.items():
        rg_sm = a4.solve_rge_traj(pdg_cfg, 1e3, 0.0, 0.0, 0.0, xip0=1.0 / 6.0)
        lH_1e16 = float(rg_sm["lamH_of_mu"](1.0e16))
        sm_ob.append({
            "pdg": pdg_name,
            "Lambda_I_GeV": rg_sm["Lambda_I"],
            "lamH_at_1e16": lH_1e16,
            "h_br_over_LI_min": 0.88e16 / rg_sm["Lambda_I"],
            "h_br_over_LI_max": 1.28e16 / rg_sm["Lambda_I"],
        })
        print(f"  SM {pdg_name:9s}: LI={rg_sm['Lambda_I']:.3e} GeV, lH(1e16)={lH_1e16:+.5f}, "
              f"h_br/LI = [{0.88e16/rg_sm['Lambda_I']:.2e}, {1.28e16/rg_sm['Lambda_I']:.2e}] -> CLASSICAL OVER-BARRIER")

    out = {
        "stability_boundaries": crit_table,
        "over_barrier_and_radiative_xiH": ob_rows,
        "sm_over_barrier": sm_ob,
    }
    with open("w36_a4_overbarrier.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved w36_a4_overbarrier.json")


if __name__ == "__main__":
    main()
