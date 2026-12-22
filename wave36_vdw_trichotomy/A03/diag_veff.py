#!/usr/bin/env python3
import numpy as np
from ewpt_w36_a3 import SW35Model

def inspect_model(label, mp, lhp, mu3, lp=0.2, mu1=0.0):
    m = SW35Model(M_phi=mp, lam_Hp=lhp, mu_3=mu3, lam_p=lp, mu_1=mu1)
    print(f"\n=== {label} (M_phi={mp}, lam_Hp={lhp}, mu_3={mu3}, valid={m.valid}, reason={m.invalid_reason}) ===")
    if not m.valid:
        return
    print(f"  v_phi={m.v_phi:.2f}, m_phi2={m.m_phi2:.1f}, mu_H2={m.mu_H2:.1f}, lam_H={m.lam_H:.4f}, sin_th={m.sin_theta:+.4f}")
    # Check T=0 CW shift!
    hs = np.linspace(0, 300, 61)
    vt0 = np.array([m.V_tree(h, m.v_phi) for h in hs])
    ve0 = np.array([m.V_eff(h, m.v_phi, 0.0) for h in hs])
    print(f"  T=0 min h: tree={hs[np.argmin(vt0)]:.1f} GeV, 1-loop(no CT)={hs[np.argmin(ve0)]:.1f} GeV")
    for T in [60, 100, 120, 140, 150, 160, 180]:
        ve = np.array([m.V_eff(h, m.v_phi, T) - m.V_eff(0.0, m.v_phi, T) for h in hs])
        h_min = hs[np.argmin(ve)]
        v_min = ve[np.argmin(ve)]
        v_max = np.max(ve[:np.argmin(ve)+1]) if np.argmin(ve) > 0 else 0.0
        print(f"  T={T:3d} GeV: h_min={h_min:5.1f}, V(h_min)-V(0)={v_min:+.3e}, barrier={v_max:+.3e}")

inspect_model("SM", 500.0, 0.0, 0.0)
inspect_model("Z2_300_l07", 300.0, 0.70, 0.0)
inspect_model("Z2_150_l07", 150.0, 0.70, 0.0)
inspect_model("Z2_120_l07", 120.0, 0.70, 0.0)
inspect_model("Z2_150_l10", 150.0, 1.00, 0.0)
inspect_model("sZ2_300_mu10", 300.0, 0.70, 10.0)
inspect_model("sZ2_300_mu100", 300.0, 0.70, 100.0)
inspect_model("sZ2_200_mu50", 200.0, 0.70, 50.0)
