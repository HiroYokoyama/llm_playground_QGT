"""
Scan Gate 1 (2-loop EW vacuum stability), Gate 2 (no Landau pole < M_P),
and Gate 6 (LHC invisible decay & mixing bounds) for a real Z2 singlet portal
coupled to the SM Higgs.
"""
import json
import numpy as np
from rge_2loop import (
    M_P, V_EW, PDG_MH, PDG_MT, PDG_ALPHAS, PDG_MH_ERR, PDG_MT_ERR, run_rge
)


def sin_theta_broken(M_phi, lam_Hphi, lam_phi):
    """Leading mixing angle sin(theta) for broken Z2 singlet (M_phi >> m_H)."""
    if M_phi <= PDG_MH:
        # Exact 2x2 diagonalization not needed in detail here; return large flag
        return min(1.0, lam_Hphi * V_EW / np.sqrt(2.0 * lam_phi) / max(M_phi, 1.0))
    v_phi = M_phi / np.sqrt(2.0 * lam_phi)
    m_mix2 = lam_Hphi * V_EW * v_phi
    denom = M_phi**2 - PDG_MH**2
    if denom <= 0:
        return 1.0
    return float(0.5 * np.sin(np.arctan(2.0 * m_mix2 / denom)))


def br_h_inv(M_phi, lam_Hphi):
    """Invisible Higgs branching ratio for unbroken Z2 singlet with M_phi < m_H/2."""
    if M_phi >= PDG_MH / 2.0:
        return 0.0
    gamma_inv = (lam_Hphi**2 * V_EW**2 / (32.0 * np.pi * PDG_MH)) * np.sqrt(1.0 - 4.0 * M_phi**2 / PDG_MH**2)
    gamma_sm = 4.07e-3  # GeV (SM Higgs total width at 125.25 GeV)
    return float(gamma_inv / (gamma_sm + gamma_inv))


def scan_rg_only():
    """Unbroken Z2 (no tree-level threshold jump): pure RG stabilization."""
    print("=== Unbroken Z2 (Pure RG Stabilization, No Threshold Jump) ===")
    results = []
    lam_Hp_vals = [0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50, 0.55]
    for M_phi in [1e3, 1e6, 1e9]:
        min_stab_lamHp = None
        max_nolandau_lamHp = None
        for lam_Hp in lam_Hp_vals:
            res = run_rge(M_phi=M_phi, lam_Hphi_thr=lam_Hp, lam_phi_thr=0.01,
                          use_threshold_jump=False, max_step=0.08)
            row = {
                "M_phi": M_phi,
                "lam_Hphi": lam_Hp,
                "lam_phi": 0.01,
                "use_jump": False,
                "stable_to_MP": res["stable_to_MP"],
                "landau_hit": res["landau_hit"],
                "landau_mu": res["landau_mu"],
                "min_lamH": res["min_lamH"],
                "mu_I": res["mu_I"],
                "lamH_MP": res["lamH_MP"],
                "lamHp_MP": res["lamHp_MP"],
                "lamp_MP": res["lamp_MP"],
                "max_coupling": res["max_coupling"],
                "br_inv": br_h_inv(M_phi, lam_Hp),
            }
            results.append(row)
            if res["stable_to_MP"] and min_stab_lamHp is None:
                min_stab_lamHp = lam_Hp
            if not res["landau_hit"]:
                max_nolandau_lamHp = lam_Hp
            print(f"  M_phi={M_phi:.0e}, lam_Hp={lam_Hp:.2f}: "
                  f"stab={str(res['stable_to_MP']):5s}, landau={str(res['landau_hit']):5s}, "
                  f"min_lamH={res['min_lamH']:+.5f}, lamH(MP)={res['lamH_MP']:+.5f}, "
                  f"lamHp(MP)={res['lamHp_MP']:+.4f}, lamp(MP)={res['lamp_MP']:+.4f}")
        print(f"  --> M_phi={M_phi:.0e}: min stable lam_Hp={min_stab_lamHp}, max no-Landau lam_Hp={max_nolandau_lamHp}\n")
    return results


def scan_threshold_jump():
    """Broken Z2: tree-level threshold jump delta_lam_H = lam_Hphi^2 / (4 * lam_phi)."""
    print("=== Broken Z2 (Tree-Level Threshold Jump delta_lam_H = lam_Hphi^2 / (4*lam_phi)) ===")
    results = []
    configs = [
        # (M_phi, lam_phi, lam_Hphi)
        (1e3, 0.01, 0.025),
        (1e3, 0.01, 0.030),
        (1e3, 0.01, 0.040),
        (1e3, 0.005, 0.020),
        (1e3, 0.001, 0.010),
        (1e6, 0.01, 0.025),
        (1e6, 0.01, 0.030),
        (1e6, 0.01, 0.040),
        (1e6, 0.005, 0.020),
        (1e6, 0.001, 0.010),
        (1e6, 0.001, 0.015),
        (1e9, 0.01, 0.025),
        (1e9, 0.01, 0.030),
        (1e9, 0.005, 0.020),
        (1e9, 0.001, 0.010),
        (1e9, 0.001, 0.015),
        (1e10, 0.01, 0.025),
        (1e10, 0.01, 0.030),
        (1e10, 0.005, 0.020),
        (1e10, 0.001, 0.010),
    ]
    for M_phi, lam_phi, lam_Hp in configs:
        res = run_rge(M_phi=M_phi, lam_Hphi_thr=lam_Hp, lam_phi_thr=lam_phi,
                      use_threshold_jump=True, max_step=0.08)
        st = sin_theta_broken(M_phi, lam_Hp, lam_phi)
        row = {
            "M_phi": M_phi,
            "lam_phi": lam_phi,
            "lam_Hphi": lam_Hp,
            "delta_lam_H": res["delta_lam_jump"],
            "use_jump": True,
            "stable_to_MP": res["stable_to_MP"],
            "landau_hit": res["landau_hit"],
            "min_lamH": res["min_lamH"],
            "mu_I": res["mu_I"],
            "lamH_MP": res["lamH_MP"],
            "lamHp_MP": res["lamHp_MP"],
            "lamp_MP": res["lamp_MP"],
            "max_coupling": res["max_coupling"],
            "sin_theta": st,
            "lhc_pass": st < 0.2,
        }
        results.append(row)
        print(f"  M_phi={M_phi:.0e}, lamp={lam_phi:.3f}, lamHp={lam_Hp:.3f} (dlam={res['delta_lam_jump']:.4f}): "
              f"stab={str(res['stable_to_MP']):5s}, min_lamH={res['min_lamH']:+.5f}, "
              f"lamH(MP)={res['lamH_MP']:+.5f}, sin_th={st:.2e}, LHC={st<0.2}")
    return results


def scan_pdg_uncertainty_rg(lam_Hp=0.35, M_phi=1e3):
    """Test PDG +/-1sigma stability margin for pure RG benchmark."""
    print(f"\n=== PDG +/-1sigma Check (Unbroken Z2, M_phi={M_phi:.0e}, lam_Hp={lam_Hp:.2f}) ===")
    out = []
    for label, mh, mt in [
        ("central", PDG_MH, PDG_MT),
        ("Mt+1s", PDG_MH, PDG_MT + PDG_MT_ERR),
        ("MH-1s", PDG_MH - PDG_MH_ERR, PDG_MT),
        ("worst (MH-1s, Mt+1s)", PDG_MH - PDG_MH_ERR, PDG_MT + PDG_MT_ERR),
        ("best  (MH+1s, Mt-1s)", PDG_MH + PDG_MH_ERR, PDG_MT - PDG_MT_ERR),
    ]:
        res = run_rge(MH=mh, Mt=mt, M_phi=M_phi, lam_Hphi_thr=lam_Hp, lam_phi_thr=0.01,
                      use_threshold_jump=False, max_step=0.08)
        out.append({
            "label": label, "MH": mh, "Mt": mt,
            "stable_to_MP": res["stable_to_MP"], "min_lamH": res["min_lamH"],
            "lamH_MP": res["lamH_MP"], "landau_hit": res["landau_hit"]
        })
        print(f"  {label:22s}: stab={str(res['stable_to_MP']):5s}, min_lamH={res['min_lamH']:+.5f}, "
              f"lamH(MP)={res['lamH_MP']:+.5f}, landau={res['landau_hit']}")
    return out


if __name__ == "__main__":
    r_rg = scan_rg_only()
    r_jump = scan_threshold_jump()
    r_pdg = scan_pdg_uncertainty_rg(lam_Hp=0.35, M_phi=1e3)
    with open("stability_scan_results.json", "w") as f:
        json.dump({"rg_only": r_rg, "threshold_jump": r_jump, "pdg_margin_rg_035": r_pdg}, f, indent=2)
    print("\nSaved stability_scan_results.json")
