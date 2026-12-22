#!/usr/bin/env python3
"""
Wave 36 Track A3 (Refined with Exact 1-Loop Finite Counterterms):
1. Locks T=0 VEV (v = 246.22 GeV, v_phi) and masses (M_h = 125.10 GeV, M_phi)
   exactly via 1-loop finite counterterms dV_CT(h, phi).
2. Scans the exact W35 domain:
     M_phi in [100, 1500] GeV, lam_Hp in [0.30, 0.70], mu_3 in [0, 850] GeV,
     including the light 2-step region M_phi in [100, 150] GeV where m_phi^2 < 0
     and small lam_phi (0.05, 0.1, 0.2).
3. Scans a diagnostic extension (lam_Hp up to 2.5, and mu_1 != 0) to pinpoint
   the exact threshold where strong FOPT (v_n/T_n > 1) and LISA/DECIGO/BBO GW
   signals actually turn on.
4. Runs exact 3D bounce action S_3(T)/T = 140 with path deformation and computes
   Omega_GW(f) h^2, LISA/DECIGO/BBO SNRs, sin(theta), delta_kappa_lambda, delta_sigma_Zh.
"""

import json
import csv
import math
import numpy as np
from scipy import optimize
import ewpt_w36_a3 as base

V_EW = base.V_EW
M_H = base.M_H
G_STAR = base.G_STAR


class SW35Renormalized(base.SW35Model):
    """SW35Model with exact 1-loop finite counterterms locking T=0 minimum & masses."""
    def __init__(self, M_phi, lam_Hp, mu_3, lam_p=0.2, mu_1=0.0):
        self.ct_dmuH2 = 0.0
        self.ct_dlamH = 0.0
        self.ct_dmphi2 = 0.0
        self.ct_dlamHp = 0.0
        self.ct_dtphi = 0.0
        self.ct_ok = False
        super().__init__(M_phi, lam_Hp, mu_3, lam_p=lam_p, mu_1=mu_1)
        if self.valid:
            self._compute_counterterms()

    def _V_cw_only(self, h, phi):
        mW2, mZ2, mt2, mG2, m1_2, m2_2, _ = self._masses_and_thermal(h, phi, 0.0)
        pref = 1.0 / (64.0 * math.pi**2)
        return float(pref * (
            6.0 * self._cw_term(mW2, 5.0 / 6.0)
            + 3.0 * self._cw_term(mZ2, 5.0 / 6.0)
            - 12.0 * self._cw_term(mt2, 1.5)
            + 3.0 * self._cw_term(mG2, 1.5)
            + 1.0 * self._cw_term(m1_2, 1.5)
            + 1.0 * self._cw_term(m2_2, 1.5)
        ))

    def _compute_counterterms(self):
        v = self.v
        vp = self.v_phi
        eh = 0.15
        ep = 0.15

        f0 = self._V_cw_only(v, vp)
        fh = (self._V_cw_only(v + eh, vp) - self._V_cw_only(v - eh, vp)) / (2.0 * eh)
        fp = (self._V_cw_only(v, vp + ep) - self._V_cw_only(v, vp - ep)) / (2.0 * ep)
        fhh = (self._V_cw_only(v + eh, vp) - 2.0 * f0 + self._V_cw_only(v - eh, vp)) / (eh * eh)
        fpp = (self._V_cw_only(v, vp + ep) - 2.0 * f0 + self._V_cw_only(v, vp - ep)) / (ep * ep)
        fhp = (
            self._V_cw_only(v + eh, vp + ep) - self._V_cw_only(v + eh, vp - ep)
            - self._V_cw_only(v - eh, vp + ep) + self._V_cw_only(v - eh, vp - ep)
        ) / (4.0 * eh * ep)

        # Solve 5 linear equations for dV_CT = -0.5 dmuH2 h^2 + 0.25 dlamH h^4 + 0.5 dmphi2 phi^2 + 0.25 dlamHp h^2 phi^2 + dtphi phi
        # 1) d(CT)/dh = -dmuH2 v + dlamH v^3 + 0.5 dlamHp v vp^2 = -fh
        # 2) d^2(CT)/dh^2 = -dmuH2 + 3 dlamH v^2 + 0.5 dlamHp vp^2 = -fhh
        # From (2) - (1)/v: 2 dlamH v^2 = -fhh + fh/v
        self.ct_dlamH = float((-fhh + fh / v) / (2.0 * v**2))

        if abs(vp) < 1e-6:
            # Z2-symmetric: dlamHp = 0, dmphi2 = -fpp, dtphi = -fp
            self.ct_dlamHp = 0.0
            self.ct_dmphi2 = float(-fpp)
            self.ct_dtphi = float(-fp)
        else:
            # 3) d^2(CT)/dh dp = dlamHp v vp = -fhp
            self.ct_dlamHp = float(-fhp / (v * vp))
            # 4) d^2(CT)/dp^2 = dmphi2 + 0.5 dlamHp v^2 = -fpp
            self.ct_dmphi2 = float(-fpp - 0.5 * self.ct_dlamHp * v**2)
            # 5) d(CT)/dp = (dmphi2 + 0.5 dlamHp v^2) vp + dtphi = -fp
            self.ct_dtphi = float(-fp - (self.ct_dmphi2 + 0.5 * self.ct_dlamHp * v**2) * vp)

        self.ct_dmuH2 = float(self.ct_dlamH * v**2 + 0.5 * self.ct_dlamHp * vp**2 + fh / v)
        self.ct_ok = True

    def V_eff(self, h, phi, T):
        val = super().V_eff(h, phi, T)
        if self.ct_ok:
            val = val + (
                -0.5 * self.ct_dmuH2 * h * h
                + 0.25 * self.ct_dlamH * h**4
                + 0.5 * self.ct_dmphi2 * phi * phi
                + 0.25 * self.ct_dlamHp * h * h * phi * phi
                + self.ct_dtphi * phi
            )
        return val


def scan_1d_and_2d(label, model):
    """Fast exact check of T_c and v_c/T_c including 2-step (0,0)->(0,phi)->(v,v_phi) transitions."""
    if not model.valid:
        return None
    T_grid = np.linspace(30.0, 260.0, 47)
    dVs = []
    mins = []
    for T in T_grid:
        sm, bm = model.find_minima_at_T(float(T))
        dVs.append(bm[2] - sm[2])
        mins.append((sm, bm))
    # Find sign change
    idx_c = None
    for i in range(len(T_grid) - 1):
        if dVs[i] <= 0.0 and dVs[i + 1] > 0.0:
            if mins[i][1][0] > 15.0:
                idx_c = i
                break
    if idx_c is None:
        return None
    try:
        T_c = float(optimize.brentq(
            lambda T: model.find_minima_at_T(float(T))[1][2] - model.find_minima_at_T(float(T))[0][2],
            float(T_grid[idx_c]), float(T_grid[idx_c + 1]), xtol=0.1
        ))
    except ValueError:
        T_c = float(0.5 * (T_grid[idx_c] + T_grid[idx_c + 1]))
    sm_c, bm_c = model.find_minima_at_T(T_c)
    vc = bm_c[0]
    vc_Tc = vc / T_c
    return {
        'label': label,
        'M_phi': model.M_phi, 'lam_Hp': model.lam_Hp, 'mu_3': model.mu_3,
        'lam_p': model.lam_p, 'mu_1': model.mu_1,
        'v_phi': model.v_phi, 'sin_theta': model.sin_theta,
        'delta_kappa_lam_tree': model.delta_kappa_lambda,
        'delta_kappa_lam_1loop_phi': model.delta_kappa_lambda_1loop_phi,
        'delta_kappa_lam_tot': model.delta_kappa_lambda_tot,
        'delta_sigma_Zh_tree': model.delta_sigma_Zh,
        'T_c': T_c, 'v_c': vc, 'vc_Tc': vc_Tc,
        'phi_sym_c': sm_c[1], 'phi_brk_c': bm_c[1],
        'is_2step': abs(sm_c[1] - model.v_phi) > 20.0,
    }


def main():
    print("\n=== WAVE 36 TRACK A3 (REFINED WITH EXACT T=0 COUNTERTERMS) ===\n")

    # 1. Verify T=0 counterterm renormalization locks exact SM VEV
    sm = SW35Renormalized(M_phi=500.0, lam_Hp=0.0, mu_3=0.0)
    hs = np.linspace(200.0, 260.0, 61)
    vs = [sm.V_eff(h, 0.0, 0.0) for h in hs]
    print(f"SM T=0 CT check: h_min={hs[int(np.argmin(vs))]:.1f} GeV (target 246.22 GeV), sin_th={sm.sin_theta:.6f}")

    # 2. Region A: Exact W35 constrained domain (lam_Hp in [0.30, 0.70], |sin theta| < 0.2)
    print("\n--- Region A: W35 Constrained Domain (lam_Hp <= 0.70, |sin theta| < 0.2) ---")
    region_a_cases = [
        # Light 2-step Z2-symmetric candidates (m_phi^2 < 0 requires M_phi < sqrt(lam_Hp/2)*v ~ 145.7 GeV)
        ("A1_2step_100_l07_p005", 100.0, 0.70, 0.0, 0.05, 0.0),
        ("A2_2step_100_l07_p01",  100.0, 0.70, 0.0, 0.10, 0.0),
        ("A3_2step_110_l07_p005", 110.0, 0.70, 0.0, 0.05, 0.0),
        ("A4_2step_120_l07_p005", 120.0, 0.70, 0.0, 0.05, 0.0),
        ("A5_2step_120_l07_p01",  120.0, 0.70, 0.0, 0.10, 0.0),
        ("A6_2step_130_l07_p005", 130.0, 0.70, 0.0, 0.05, 0.0),
        ("A7_2step_140_l07_p005", 140.0, 0.70, 0.0, 0.05, 0.0),
        # Soft Z2-breaking mu_3 != 0 inside W35 domain
        ("A8_sZ2_120_l07_m10",    120.0, 0.70, 10.0, 0.10, 0.0),
        ("A9_sZ2_200_l07_m30",    200.0, 0.70, 30.0, 0.20, 0.0),
        ("A10_sZ2_300_l07_m50",   300.0, 0.70, 50.0, 0.20, 0.0),
        ("A11_sZ2_500_l07_m150",  500.0, 0.70, 150.0, 0.20, 0.0),
        ("A12_sZ2_1000_l07_m100", 1000.0, 0.70, 100.0, 0.20, 0.0),
        ("A13_sZ2_1000_l07_m750", 1000.0, 0.70, 750.0, 0.20, 0.0),
        ("A14_sZ2_1500_l07_m850", 1500.0, 0.70, 850.0, 0.20, 0.0),
        ("A15_sZ2_300_l07_m0",    300.0, 0.70, 0.0, 0.20, 0.0),
        ("A16_sZ2_500_l05_m0",    500.0, 0.50, 0.0, 0.20, 0.0),
        ("A17_sZ2_1000_l03_m0",   1000.0, 0.30, 0.0, 0.20, 0.0),
    ]

    region_a_results = []
    for label, mp, lhp, mu3, lp, mu1 in region_a_cases:
        m = SW35Renormalized(mp, lhp, mu3, lam_p=lp, mu_1=mu1)
        if not m.valid:
            print(f"  [{label}] INVALID: {m.invalid_reason}")
            region_a_results.append({'label': label, 'valid': False, 'reason': m.invalid_reason})
            continue
        r = scan_1d_and_2d(label, m)
        if r is None:
            print(f"  [{label}] crossover / no FOPT | sin_th={m.sin_theta:+.4f}, dk_lam={m.delta_kappa_lambda_tot:+.4f}, dsig_Zh={m.delta_sigma_Zh:+.4f}")
            region_a_results.append({
                'label': label, 'valid': True, 'has_fopt': False,
                'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': lp,
                'sin_theta': m.sin_theta, 'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
                'delta_sigma_Zh_tree': m.delta_sigma_Zh,
            })
            continue
        print(f"  [{label}] T_c={r['T_c']:6.2f}, v_c/T_c={r['vc_Tc']:.3f}, 2step={r['is_2step']}, "
              f"phi_sym={r['phi_sym_c']:+.1f}, sin_th={r['sin_theta']:+.4f}, dk_lam={r['delta_kappa_lam_tot']:+.4f}")
        if r['vc_Tc'] >= 0.7:
            ew = base.analyze_ewpt(m, fast_scan=False)
            r['ewpt'] = ew
            if ew and ew.get('nucleated'):
                gw = base.compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.95)
                r['gw_vw095'] = gw
                gw06 = base.compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.60)
                r['gw_vw060'] = gw06
                print(f"    -> NUCLEATED! T_n={ew['T_n']:.2f}, v_n/T_n={ew['vn_Tn']:.3f}, "
                      f"alpha={ew['alpha']:.4f}, beta/H={ew['beta_H']:.1f}, S3/T={ew['S3_Tn']:.1f} | "
                      f"Om_pk={gw['Omega_peak_h2']:.2e} @ {gw['f_peak_Hz']:.2e} Hz | "
                      f"SNR LISA={gw['SNR_LISA_4yr']:.2f}, DECIGO={gw['SNR_DECIGO_4yr']:.2e}, BBO={gw['SNR_BBO_4yr']:.2e}")
            else:
                print(f"    -> bounce status: {ew}")
        region_a_results.append(r)

    # 3. Region B: Diagnostic Extension (beyond lam_Hp = 0.70 OR mu_1 != 0) to locate exact FOPT/LISA boundary
    print("\n--- Region B: Threshold Extension (lam_Hp > 0.70 or cubic mu_1 != 0) ---")
    region_b_cases = [
        ("B1_2step_150_l10_p01",  150.0, 1.00, 0.0, 0.10, 0.0),
        ("B2_2step_180_l12_p01",  180.0, 1.20, 0.0, 0.10, 0.0),
        ("B3_2step_200_l15_p01",  200.0, 1.50, 0.0, 0.10, 0.0),
        ("B4_2step_250_l22_p01",  250.0, 2.20, 0.0, 0.10, 0.0),
        ("B5_1step_250_l15_p05",  250.0, 1.50, 0.0, 0.50, 0.0),
        ("B6_1step_300_l20_p05",  300.0, 2.00, 0.0, 0.50, 0.0),
        ("B7_1step_400_l25_p05",  400.0, 2.50, 0.0, 0.50, 0.0),
        ("B8_cubic_300_l07_m30_mu1_-200", 300.0, 0.70, 30.0, 0.20, -200.0),
        ("B9_cubic_300_l07_m40_mu1_-300", 300.0, 0.70, 40.0, 0.20, -300.0),
        ("B10_cubic_500_l07_m100_mu1_-500", 500.0, 0.70, 100.0, 0.20, -500.0),
    ]

    region_b_results = []
    for label, mp, lhp, mu3, lp, mu1 in region_b_cases:
        m = SW35Renormalized(mp, lhp, mu3, lam_p=lp, mu_1=mu1)
        if not m.valid:
            print(f"  [{label}] INVALID: {m.invalid_reason}")
            region_b_results.append({'label': label, 'valid': False, 'reason': m.invalid_reason})
            continue
        r = scan_1d_and_2d(label, m)
        if r is None:
            print(f"  [{label}] crossover / no FOPT | sin_th={m.sin_theta:+.4f}, dk_lam={m.delta_kappa_lambda_tot:+.4f}")
            region_b_results.append({
                'label': label, 'valid': True, 'has_fopt': False,
                'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': lp, 'mu_1': mu1,
                'sin_theta': m.sin_theta, 'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
            })
            continue
        print(f"  [{label}] T_c={r['T_c']:6.2f}, v_c/T_c={r['vc_Tc']:.3f}, 2step={r['is_2step']}, "
              f"phi_sym={r['phi_sym_c']:+.1f}, sin_th={r['sin_theta']:+.4f}, dk_lam={r['delta_kappa_lam_tot']:+.4f}")
        if r['vc_Tc'] >= 0.7:
            ew = base.analyze_ewpt(m, fast_scan=False)
            r['ewpt'] = ew
            if ew and ew.get('nucleated'):
                gw = base.compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.95)
                r['gw_vw095'] = gw
                gw06 = base.compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.60)
                r['gw_vw060'] = gw06
                print(f"    -> NUCLEATED! T_n={ew['T_n']:.2f}, v_n/T_n={ew['vn_Tn']:.3f}, "
                      f"alpha={ew['alpha']:.4f}, beta/H={ew['beta_H']:.1f}, S3/T={ew['S3_Tn']:.1f} | "
                      f"Om_pk={gw['Omega_peak_h2']:.2e} @ {gw['f_peak_Hz']:.2e} Hz | "
                      f"SNR LISA={gw['SNR_LISA_4yr']:.2f}, DECIGO={gw['SNR_DECIGO_4yr']:.2e}, BBO={gw['SNR_BBO_4yr']:.2e}")
            else:
                print(f"    -> bounce status: {ew}")
        region_b_results.append(r)

    # 4. Also compute exact maximum |sin theta| allowed by |sin theta| < 0.2 and FCC-ee 0.2% precision
    print("\n--- Exact mu_3 upper bound from |sin theta| < 0.2 & FCC-ee 2-sigma (|sin theta| > 0.063) ---")
    bounds = []
    for mp in [150, 200, 300, 400, 500, 750, 1000, 1250, 1500]:
        for lhp in [0.30, 0.70]:
            mu3_lhc = None
            mu3_fcc = None
            for mu3 in np.linspace(0.0, 1200.0, 1201):
                m = base.SW35Model(mp, lhp, float(mu3), lam_p=0.2)
                if m.valid:
                    mu3_lhc = float(mu3)
                    if abs(m.sin_theta) >= math.sqrt(2.0 * 0.002) and mu3_fcc is None:
                        mu3_fcc = float(mu3)
            # Get exact collider shifts at mu3_lhc
            ml = base.SW35Model(mp, lhp, mu3_lhc, lam_p=0.2) if mu3_lhc is not None else None
            entry = {
                'M_phi': mp, 'lam_Hp': lhp,
                'mu3_max_LHC_02': mu3_lhc,
                'mu3_FCCee_2sig': mu3_fcc,
                'sin_theta_at_max': ml.sin_theta if ml else None,
                'delta_kappa_lam_tot_at_max': ml.delta_kappa_lambda_tot if ml else None,
                'delta_sigma_Zh_at_max': ml.delta_sigma_Zh if ml else None,
            }
            bounds.append(entry)
            if lhp == 0.70:
                print(f"  M_phi={mp:4d} GeV, lam_Hp={lhp:.2f}: mu3_max(|s_th|<0.2)={mu3_lhc} GeV, "
                      f"mu3_FCCee(2sig)={mu3_fcc} GeV, "
                      f"dk_lam(max)={ml.delta_kappa_lambda_tot:+.4f}, dsig_Zh(max)={ml.delta_sigma_Zh:+.4f}")

    out = {
        'region_A_W35_constrained': region_a_results,
        'region_B_threshold_extension': region_b_results,
        'mu3_collider_bounds': bounds,
    }
    with open('/working_dir/c_95e26e162b7204d5/sw35_ewpt_gw_refined.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\nSaved refined results to sw35_ewpt_gw_refined.json.")

if __name__ == '__main__':
    main()
