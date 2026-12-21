"""
Wave 8 Agent 3: Comprehensive Numerical Experiment Suite
Dynamical Backreaction & Bounce Regularization of 2D Double-Null Black Hole
"""

import json
import time
import numpy as np
from dn_solver import (
    M0_DEFAULT, RM_DEFAULT, L2_HAYWARD, C2_N5, C1_N5, C0_N5,
    m_hayward, F_hayward, m_n5, F_n5, static_unfolding_kappa,
    solve_double_null,
)

def main():
    t0 = time.time()
    results = {}

    # ------------------------------------------------------------------
    # 0. Exact Static Baseline Properties (Hayward vs n=5)
    # ------------------------------------------------------------------
    print("=== 0. EXACT STATIC BASELINE PROPERTIES (M0=1.0, r_-=0.5) ===")
    Fh_05, Fhp_05, Fhpp_05 = F_hayward(0.5)
    F5_05, F5p_05, F5pp_05 = F_n5(0.5)
    h = 1e-4
    F5ppp_05 = (F_n5(0.5+2*h)[0] - 2*F_n5(0.5+h)[0] + 2*F_n5(0.5-h)[0] - F_n5(0.5-2*h)[0]) / (2*h**3)
    print(f"Hayward: l^2 = {L2_HAYWARD:.6f}, F(0.5)={Fh_05:.2e}, F'(0.5)={Fhp_05:.6f}, kappa_-={0.5*abs(Fhp_05):.6f}")
    print(f"n=5    : c2={C2_N5:.4f}, c1={C1_N5:.4f}, c0={C0_N5:.4f}, F(0.5)={F5_05:.2e}, F'(0.5)={F5p_05:.2e}, F''(0.5)={F5pp_05:.2e}, F'''(0.5)={F5ppp_05:.4f}")

    # ------------------------------------------------------------------
    # 1. Static Accuracy (A_phi = 0) & Grid Convergence (N=100 vs N=200)
    # ------------------------------------------------------------------
    print("\n=== 1. STATIC ACCURACY (A_phi=0) & CONVERGENCE (N=100 vs N=200) ===")
    conv = []
    for mod in ['hayward', 'n5_static', 'cure_a', 'cure_b_n5']:
        hb = 0.0 if mod != 'cure_b_n5' else 1e-2
        r100 = solve_double_null(model=mod, N=100, A_phi=0.0, hbar_eff=hb)
        r200 = solve_double_null(model=mod, N=200, A_phi=0.0, hbar_eff=hb)
        ratio = abs(r100['dm_end']) / max(abs(r200['dm_end']), 1e-16) if mod != 'cure_b_n5' else (
            abs(r100['dm_end'] - r200['dm_end']) / max(abs(r200['dm_end']), 1e-16)
        )
        row = {
            'model': mod,
            'hbar_eff': hb,
            'N100_dm_end': r100['dm_end'],
            'N200_dm_end': r200['dm_end'],
            'N100_kappa_eff': r100['kappa_eff'],
            'N200_kappa_eff': r200['kappa_eff'],
            'N100_r_min': r100['r_min'],
            'N200_r_min': r200['r_min'],
            'N100_max_psi2': r100['max_abs_psi2'],
            'N200_max_psi2': r200['max_abs_psi2'],
            'ratio_100_to_200': float(ratio),
        }
        conv.append(row)
        print(f"  {mod:10s} (hbar={hb:.3f}): N100 dm={r100['dm_end']:+.3e}, N200 dm={r200['dm_end']:+.3e}, "
              f"ratio={ratio:.2f}, k200={r200['kappa_eff']:.5f}")
    results['convergence_static'] = conv

    # Also test convergence at A_phi = 5e-2 (dynamical PDE convergence N=100 vs N=200)
    print("\n=== 1b. DYNAMICAL CONVERGENCE (A_phi = 5e-2, N=100 vs N=200) ===")
    conv_dyn = []
    for mod, hb in [('hayward', 0.0), ('n5_static', 0.0), ('cure_a', 0.0), ('cure_b_n5', 1e-2)]:
        r100 = solve_double_null(model=mod, N=100, A_phi=5e-2, hbar_eff=hb)
        r200 = solve_double_null(model=mod, N=200, A_phi=5e-2, hbar_eff=hb)
        rel_diff_dm = abs(r100['dm_end'] - r200['dm_end']) / max(abs(r200['dm_end']), 1e-12)
        rel_diff_k = abs(r100['kappa_eff'] - r200['kappa_eff']) / max(abs(r200['kappa_eff']), 1e-12) if r200['kappa_eff'] > 0 else 0.0
        row = {
            'model': mod, 'hbar_eff': hb,
            'N100_dm_end': r100['dm_end'], 'N200_dm_end': r200['dm_end'],
            'rel_diff_dm': float(rel_diff_dm),
            'N100_kappa_eff': r100['kappa_eff'], 'N200_kappa_eff': r200['kappa_eff'],
            'rel_diff_kappa': float(rel_diff_k),
            'N100_r_min': r100['r_min'], 'N200_r_min': r200['r_min'],
        }
        conv_dyn.append(row)
        print(f"  {mod:10s} (A=0.05, hbar={hb:.3f}): N100 dm={r100['dm_end']:+.6f}, N200 dm={r200['dm_end']:+.6f}, "
              f"rel_dm={rel_diff_dm:.2e}, k200={r200['kappa_eff']:.5f}")
    results['convergence_dynamical'] = conv_dyn

    # ------------------------------------------------------------------
    # 2. Amplitude Sweep: Hayward vs n=5 static vs Cure A (N=150)
    # ------------------------------------------------------------------
    print("\n=== 2. AMPLITUDE SWEEP (N=150): Hayward vs Static n=5 vs Cure A ===")
    A_list = [0.0, 1e-3, 1e-2, 5e-2]
    sweep = []
    for A in A_list:
        for mod in ['hayward', 'n5_static', 'cure_a']:
            res = solve_double_null(model=mod, N=150, A_phi=A, hbar_eff=0.0)
            sweep.append(res)
            print(f"  A={A:7.4f} | {mod:10s} | dm_end={res['dm_end']:+.6e} | "
                  f"k_eff={res['kappa_eff']:.6f} | r*={res['r_star']:.5f} | "
                  f"max|Psi2|={res['max_abs_psi2']:.4f} | r_min={res['r_min']:.4f} | "
                  f"M_loc_max={res['max_M_loc']:.6f} | NEC_viol={res['cure_a_nec_viol']}")
    results['amplitude_sweep'] = sweep

    # Verify exact unfolding exponent for static n=5 from our PDE output
    dm_vals = [r['dm_end'] for r in sweep if r['model'] == 'n5_static' and r['A_phi'] > 0]
    k_vals = [r['kappa_eff'] for r in sweep if r['model'] == 'n5_static' and r['A_phi'] > 0]
    A_pos = [r['A_phi'] for r in sweep if r['model'] == 'n5_static' and r['A_phi'] > 0]
    if len(A_pos) >= 2:
        slope_A = np.polyfit(np.log(A_pos), np.log(k_vals), 1)[0]
        slope_dm = np.polyfit(np.log(dm_vals), np.log(k_vals), 1)[0]
        print(f"\n  n=5 static unfolding fit: kappa_eff ~ A_phi^{slope_A:.4f} (theory 4/3 = 1.3333), "
              f"kappa_eff ~ delta_m^{slope_dm:.4f} (theory 2/3 = 0.6667)")
        results['n5_unfolding_fit'] = {'exponent_A_phi': float(slope_A), 'exponent_dm': float(slope_dm)}

    # ------------------------------------------------------------------
    # 3. Cure B: Semiclassical Negative-Energy Flux Sweep at A_phi = 5e-2
    # ------------------------------------------------------------------
    print("\n=== 3. CURE B SWEEP AT A_phi = 5e-2 (N=150, profile=psi2) ===")
    hbar_list = [0.0, 1e-3, 1e-2, 5e-2]
    cure_b_n5 = []
    cure_b_h = []
    for hb in hbar_list:
        rn = solve_double_null(model='cure_b_n5', N=150, A_phi=5e-2, hbar_eff=hb, flux_profile='psi2')
        rh = solve_double_null(model='cure_b_hayward', N=150, A_phi=5e-2, hbar_eff=hb, flux_profile='psi2')
        cure_b_n5.append(rn)
        cure_b_h.append(rh)
        print(f"  hbar={hb:6.4f} | n5  : dm={rn['dm_end']:+.6f} | k_eff={rn['kappa_eff']:.6f} | "
              f"r_min={rn['r_min']:.4f} | bounce={rn['bounce']} | max|Psi2|={rn['max_abs_psi2']:.4f} | NEC_viol={rn['nec_viol_q']}")
        print(f"  hbar={hb:6.4f} | hayw: dm={rh['dm_end']:+.6f} | k_eff={rh['kappa_eff']:.6f} | "
              f"r_min={rh['r_min']:.4f} | bounce={rh['bounce']} | max|Psi2|={rh['max_abs_psi2']:.4f} | NEC_viol={rh['nec_viol_q']}")
    results['cure_b_n5_A005'] = cure_b_n5
    results['cure_b_hayward_A005'] = cure_b_h

    # Also test Cure B across A_phi in {0, 1e-3, 1e-2, 5e-2} at representative hbar_eff = 1e-2
    print("\n=== 3b. CURE B (hbar_eff=1e-2) ACROSS A_phi (N=150) ===")
    cure_b_sweep_A = []
    for A in A_list:
        rn = solve_double_null(model='cure_b_n5', N=150, A_phi=A, hbar_eff=1e-2, flux_profile='psi2')
        cure_b_sweep_A.append(rn)
        print(f"  A={A:7.4f} | cure_b_n5 (hbar=0.01): dm={rn['dm_end']:+.6f} | k_eff={rn['kappa_eff']:.6f} | "
              f"r_min={rn['r_min']:.4f} | bounce={rn['bounce']} | NEC_viol={rn['nec_viol_q']}")
    results['cure_b_n5_hbar001_sweep_A'] = cure_b_sweep_A

    # Profile sensitivity check: regularized 1/(r^4 + 0.25^4) at A_phi = 5e-2
    print("\n=== 3c. CURE B PROFILE SENSITIVITY (r4 profile at A_phi = 5e-2, N=150) ===")
    cure_b_r4 = []
    for hb in [1e-3, 1e-2, 5e-2]:
        rn = solve_double_null(model='cure_b_n5', N=150, A_phi=5e-2, hbar_eff=hb, flux_profile='r4')
        cure_b_r4.append(rn)
        print(f"  hbar={hb:6.4f} | r4 profile n5: dm={rn['dm_end']:+.6f} | k_eff={rn['kappa_eff']:.6f} | "
              f"r_min={rn['r_min']:.4f} | bounce={rn['bounce']} | rv_max={rn['final_rv_max']:+.4f}")
    results['cure_b_n5_r4_A005'] = cure_b_r4

    # ------------------------------------------------------------------
    # 4. Cure A Energy Condition (NEC) Audit: dm_eff / dM_loc profile
    # ------------------------------------------------------------------
    print("\n=== 4. CURE A EFFECTIVE NEC AUDIT (dm_eff / dM_loc at M_loc=1.0) ===")
    nec_audit = []
    for rr in [0.10, 0.25, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 2.00]:
        eps = 1e-5
        m1, _, _ = m_n5(rr, M=1.0, scale_M=1.0)
        m2, _, _ = m_n5(rr, M=1.0+eps, scale_M=1.0+eps)
        dmdM_rg = (m2 - m1) / eps
        m1s, _, _ = m_n5(rr, M=1.0, scale_M=None)
        m2s, _, _ = m_n5(rr, M=1.0+eps, scale_M=None)
        dmdM_stat = (m2s - m1s) / eps
        # For static n=5, d(m)/dM > 0 everywhere; for RG-locked Cure A, d(m)/dM < 0 inside!
        row = {'r': rr, 'dm_dM_rg_locked': float(dmdM_rg), 'dm_dM_static_n5': float(dmdM_stat)}
        nec_audit.append(row)
        print(f"  r={rr:4.2f} | dm_eff/dM (RG-locked)={dmdM_rg:+.4f} | dm_eff/dM (static n=5)={dmdM_stat:+.4f}")
    results['cure_a_nec_audit'] = nec_audit

    # Save JSON
    out_path = '/working_dir/c_59f36c3c00f771e2/wave8_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all results to {out_path} in {time.time() - t0:.2f}s.")


if __name__ == '__main__':
    main()
