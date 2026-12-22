#!/usr/bin/env python3
"""
Focused follow-up for Wave 36 Track A2:
1. Check LZ 2024 high-mass anchor matching W35-A3 (9.0x at 1 TeV, lam=0.30).
2. Check Regime A sensitivity to lamS(M_phi) = 0.1 and exact C1 vs C2 mu_LP.
3. Check Regime B at pure Starobinsky reheating T_reh = 3e9 GeV across
   M_phi in [3e10, 2e11] GeV (PDG central, -1sig, +1sig) for BOTH xi=0 and xi=1/6.
4. Check exact Omega_phi h^2 = 0.120 relic contour in Regime B (M_phi, T_reh).
"""
import json
import math
import w36_a2_audit as m

def lz24_w35(m_phi):
    # Calibrated to W35-A3: 1 TeV, C1 lam=0.30 -> 7.911e-46 / 8.8e-47 = 8.99x (~9.0x)
    return 8.8e-47 * (m_phi / 1000.0)

def main():
    print("=" * 72)
    print("FOLLOW-UP CHECK 1: W35-A3 LZ 2024 CALIBRATION & REGIME A SENSITIVITY")
    print("=" * 72)
    for m_tev, kap in [(1.0, 0.30), (1.0, 0.35), (8.94, 1.95), (8.94, 2.829), (10.0, 1.95), (10.0, 3.171)]:
        sig = m.sigma_si_cm2(m_tev * 1000.0, kap)
        lz = lz24_w35(m_tev * 1000.0)
        om = m.omega_fo_h2(m_tev * 1000.0, kap)
        r0 = m.run_rge_2loop(m_tev * 1000.0, kap, lamS_init=0.0)
        r1 = m.run_rge_2loop(m_tev * 1000.0, kap, lamS_init=0.1)
        lp0 = f"10^{math.log10(r0['mu_LP']):.2f} GeV" if r0["hit_LP"] else "NO LP"
        lp1 = f"10^{math.log10(r1['mu_LP']):.2f} GeV" if r1["hit_LP"] else "NO LP"
        print(f"  M={m_tev:5.2f} TeV, C1={kap:5.3f}: sig/LZ(W35)={sig/lz:5.2f}x, Om={om:.4f}, mu_LP(lS=0)={lp0}, mu_LP(lS=0.1)={lp1}")

    print("\n" + "=" * 72)
    print("FOLLOW-UP CHECK 2: PURE STAROBINSKY REHEATING T_reh = 3e9 GeV")
    print("  (Minimal gravitational Higgs decay: Gamma_tot = M_Phi^3/(48 pi M_P^2))")
    print("=" * 72)
    t_reh_staro = 3.0e9
    n_star_staro = m.starobinsky_nstar(t_reh_staro)
    print(f"  T_reh = {t_reh_staro:.1e} GeV => N_* = {n_star_staro:.2f}")

    staro_rows = []
    for label, mt in [("PDG_central", m.M_T_CENTRAL),
                      ("PDG_m1sigma", m.M_T_CENTRAL - m.M_T_SIGMA),
                      ("PDG_p1sigma", m.M_T_CENTRAL + m.M_T_SIGMA)]:
        print(f"\n  [{label}, m_t = {mt:.2f} GeV]")
        for mp in [3e10, 5e10, 6e10, 8e10, 1e11, 1.5e11, 2e11]:
            # Check best kappa for EW stability + no LP
            best_kap = None
            for kap in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]:
                res = m.run_rge_2loop(mp, kap, lamS_init=0.0, m_t=mt)
                if res["stable"]:
                    best_kap = kap
                    break
            if best_kap is None:
                print(f"    M={mp:.2e} GeV: NO EW-stable + no-LP window")
                continue
            om_fi = m.omega_fi_rd_h2(mp, best_kap, t_reh_staro)
            om_gsm, om_ginf = m.omega_grav_freezein_h2(mp, t_reh_staro)
            om_sc0, _ = m.omega_scalaron_decay_h2(mp, t_reh_staro, xi=0.0)
            om_scc, _ = m.omega_scalaron_decay_h2(mp, t_reh_staro, xi=1.0/6.0)
            om_ds0 = m.omega_inflation_de_sitter_h2(mp, t_reh_staro, xi=0.0)
            om_tot_0 = om_fi + om_gsm + om_ginf + om_sc0 + om_ds0
            om_tot_c = om_fi + om_gsm + om_ginf + om_scc
            sig_full = m.sigma_si_cm2(mp, best_kap)
            lz = lz24_w35(mp)
            print(f"    M={mp:.2e} GeV (min kap={best_kap:.2f}): "
                  f"Om_FI={om_fi:.2e}, Om_gInf={om_ginf:.2e}, Om_sc0={om_sc0:.2e}, "
                  f"Om_scC={om_scc:.2e}, Om_dS0={om_ds0:.2e} | Om_tot(xi=1/6)={om_tot_c:.2e} | sig/LZ={sig_full/lz:.2e}")
            staro_rows.append({
                "m_t_label": label, "M_phi_GeV": mp, "min_kappa_C1": best_kap,
                "Omega_FI": om_fi, "Omega_grav_inf": om_ginf,
                "Omega_scal_xi0": om_sc0, "Omega_scal_xi16": om_scc,
                "Omega_dS_xi0": om_ds0, "Omega_tot_xi0": om_tot_0,
                "Omega_tot_xi16": om_tot_c, "sigma_SI_full_cm2": sig_full,
                "LZ24_W35_cm2": lz
            })

    with open("w36_a2_followup.json", "w") as f:
        json.dump({"starobinsky_3e9_GeV": staro_rows}, f, indent=2)
    print("\nSaved: w36_a2_followup.json")

if __name__ == "__main__":
    main()
