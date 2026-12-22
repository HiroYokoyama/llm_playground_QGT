#!/usr/bin/env python3
"""
Ultra-high-resolution zoom on the kinematic pole edge M_phi in [62.58, 62.70] GeV
to measure the EXACT width (in MeV) of the sub-component DM + 2-loop EW stability loophole!
"""
import json
import numpy as np
import run_w37_a1 as w

# Fine scan right at M_phi >= M_H / 2 = 62.600 GeV
m_zoom = np.array([
    62.590, 62.595, 62.600, 62.602, 62.605, 62.610, 62.615,
    62.620, 62.625, 62.630, 62.635, 62.640, 62.650, 62.660, 62.680, 62.700
])
lams = [0.2291, 0.2499, 0.2766, 0.30, 0.50]

results = []
print("=== ULTRA-FINE POLE ZOOM (M_H/2 = 62.600 GeV) ===")
print(f"{'M_phi':>7s} {'dM_MeV':>7s} {'lam':>7s} {'Omega_h2':>10s} {'f_DM':>10s} {'BR_inv':>9s} {'sig_eff':>10s} {'r/LZ24':>7s} {'r/DARW':>7s} {'PASS_ALL':>8s}")
for lam in lams:
    for mp in m_zoom:
        om, _ = w.solve_omega_h2(float(mp), lam)
        bi = w.br_inv(float(mp), lam)
        sig_raw = w.sigma_si_cm2(float(mp), lam)
        f_dm = min(1.0, om / w.OMEGA_DM_TARGET)
        sig_eff = sig_raw * f_dm
        lz = w.lz24_limit_cm2(float(mp))
        dw = w.darwin_limit_cm2(float(mp))
        r_lz = sig_eff / lz
        r_dw = sig_eff / dw
        pass_all = (om <= w.OMEGA_DM_TARGET) and (bi < w.BR_INV_LHC2024) and (r_lz < 1.0)
        dm_mev = (mp - w.M_H / 2.0) * 1000.0
        row = {
            "M_phi_GeV": float(mp),
            "dM_MeV": round(dm_mev, 1),
            "lam": lam,
            "omega_h2": om,
            "f_DM": f_dm,
            "BR_inv": bi,
            "sig_SI_eff_cm2": sig_eff,
            "ratio_LZ24": r_lz,
            "ratio_DARWIN": r_dw,
            "pass_all_LHC_LZ24": pass_all,
            "pass_all_LHC_DARWIN": pass_all and (r_dw < 1.0),
        }
        results.append(row)
        if mp in [62.595, 62.600, 62.605, 62.610, 62.615, 62.620, 62.625, 62.630, 62.650]:
            print(f"{mp:7.3f} {dm_mev:7.1f} {lam:7.4f} {om:10.3e} {f_dm:10.3e} {bi:9.2e} {sig_eff:10.2e} {r_lz:7.2f} {r_dw:7.2f} {str(pass_all):>8s}")

out_path = "/working_dir/c_7b23c73c2f3e09bd/w37_a1_pole_zoom.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

# Find exact upper edge M_max where ratio_LZ24 = 1.0 at lam = 0.2291
surv_02291 = [r for r in results if r["lam"] == 0.2291 and r["pass_all_LHC_LZ24"]]
surv_02499 = [r for r in results if r["lam"] == 0.2499 and r["pass_all_LHC_LZ24"]]
surv_02766 = [r for r in results if r["lam"] == 0.2766 and r["pass_all_LHC_LZ24"]]
surv_darwin = [r for r in results if r["pass_all_LHC_DARWIN"]]
print("\n=== SUB-COMPONENT LOOPHOLE WIDTH ===")
print(f"lam=0.2291 (central stab): M_phi in [{surv_02291[0]['M_phi_GeV']:.3f}, {surv_02291[-1]['M_phi_GeV']:.3f}] GeV (width = {(surv_02291[-1]['M_phi_GeV']-surv_02291[0]['M_phi_GeV'])*1000:.1f} MeV)")
print(f"lam=0.2499 (+1sig mt):     M_phi in [{surv_02499[0]['M_phi_GeV']:.3f}, {surv_02499[-1]['M_phi_GeV']:.3f}] GeV (width = {(surv_02499[-1]['M_phi_GeV']-surv_02499[0]['M_phi_GeV'])*1000:.1f} MeV)")
print(f"lam=0.2766 (worst 1sig):   M_phi in [{surv_02766[0]['M_phi_GeV']:.3f}, {surv_02766[-1]['M_phi_GeV']:.3f}] GeV (width = {(surv_02766[-1]['M_phi_GeV']-surv_02766[0]['M_phi_GeV'])*1000:.1f} MeV)")
print(f"Any point surviving DARWIN: {len(surv_darwin)}")
print(f"Saved: {out_path}")
