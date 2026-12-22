"""Follow-up precision boundary scan for Wave 35 Track A2."""
import json
import math
import numpy as np
from run_w35_a2 import integrate_point, PDG_CENTRAL, PDG_SIGMA

M_phi_grid = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]
pdg_cases = [
    ("central", PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"]),
    ("minus1sig_stab", PDG_CENTRAL["M_H"] - PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - PDG_SIGMA["alpha_s"]),
    ("plus1sig_stab", PDG_CENTRAL["M_H"] + PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + PDG_SIGMA["alpha_s"]),
    ("minus2sig_stab", PDG_CENTRAL["M_H"] - 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - 2*PDG_SIGMA["alpha_s"]),
    ("plus2sig_stab", PDG_CENTRAL["M_H"] + 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + 2*PDG_SIGMA["alpha_s"]),
]

def find_lamHp_min(mh, mt, a_s, M_phi, lamp0=0.01):
    lo, hi = 0.01, 1.50
    if not integrate_point(mh, mt, a_s, M_phi, hi, lamp0)["ew_stable"]:
        return None
    if integrate_point(mh, mt, a_s, M_phi, lo, lamp0)["ew_stable"]:
        return lo
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if integrate_point(mh, mt, a_s, M_phi, mid, lamp0)["ew_stable"]:
            hi = mid
        else:
            lo = mid
    return hi

def find_lamHp_max_landau(mh, mt, a_s, M_phi, lamp0=0.01):
    lo, hi = 0.40, 2.50
    if integrate_point(mh, mt, a_s, M_phi, hi, lamp0)["landau_hit"] is False:
        return None
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if integrate_point(mh, mt, a_s, M_phi, mid, lamp0)["landau_hit"]:
            hi = mid
        else:
            lo = mid
    return lo

print("=== Exact Surviving Window [lamHp_min, lamHp_max(Landau)] at lam_phi(M_phi)=0.01 ===")
bounds = []
for name, mh, mt, a_s in pdg_cases:
    for M_phi in M_phi_grid:
        lmin = find_lamHp_min(mh, mt, a_s, M_phi, 0.01)
        lmax = find_lamHp_max_landau(mh, mt, a_s, M_phi, 0.01)
        row = {"pdg_case": name, "M_phi_GeV": M_phi, "lamHp_min": lmin, "lamHp_max_noLP": lmax}
        bounds.append(row)
        smin = f"{lmin:.4f}" if lmin is not None else "NONE"
        smax = f"{lmax:.4f}" if lmax is not None else ">2.50"
        print(f"  {name:15s} M_phi={M_phi:8.1e} -> [{smin}, {smax}]")

print("\n=== High lam_phi(M_phi) Landau Pole & alpha/xi_phi^2 Check at M_phi=1 TeV, lamHp=0.32 ===")
lp_scan = []
for lamp0 in [0.001, 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    r = integrate_point(PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"],
                        M_phi=1e3, lamHp0=0.32, lamp0=lamp0, xiH0=0.0, xip0=10.0,
                        alpha_over_xi2_0=3.0, alpha_sign=-1.0)
    lp_scan.append(r)
    lp_str = f"{r['mu_lp']:.2e} GeV" if r["landau_hit"] else "None"
    print(f"  lamp0={lamp0:.3f} -> Landau={lp_str:14s}, lamp(MP)={r['lamp_mp']:7.3f}, "
          f"xip(MP)={r['xip_mp']:7.3f}, alpha/xip^2(MP)={r['ratio_mp']:6.3f}, sweet={r['sweet_spot_mp']}")

with open("w35_a2_bounds.json", "w") as f:
    json.dump({"bounds": bounds, "lp_scan": lp_scan}, f, indent=2)
print("\nSaved w35_a2_bounds.json")
