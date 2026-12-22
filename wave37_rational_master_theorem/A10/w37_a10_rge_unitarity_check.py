#!/usr/bin/env python3
"""
Wave 37 Track A10 — Adversarial First-Principles Referee
Script 3: Pillar 3 — Hidden Perturbative Assumptions & RGE Stability Audit
Integrates 1-loop SM + real singlet scalar RGEs from mu = m_t to M_P.
Shows:
  1) Exact SM baseline instability scale Lambda_I vs m_t (172.07, 172.57, 173.07 GeV)
  2) Minimum portal coupling lambda_HS(m_t) required for perturbative stability lambda_H(mu) > 0 up to M_P
  3) How a UV threshold correction Delta lambda_H(Lambda_UV) (from composite Higgs / heavy VLF / moduli)
     completely eliminates the need for lambda_HS >= lambda_HS^min.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

M_P = 2.435e18
m_t0 = 172.57
t_min = 0.0
t_max = np.log(M_P / m_t0)

def rge_rhs(t, y):
    g1, g2, g3, yt, lam, lam_HS, lam_S = y
    fac = 1.0 / (16.0 * np.pi**2)
    # 1-loop SM gauge couplings (SU(5) normalized g1 = sqrt(5/3) g')
    dg1 = fac * (41.0 / 10.0) * g1**3
    dg2 = fac * (-19.0 / 6.0) * g2**3
    dg3 = fac * (-7.0) * g3**3
    # 1-loop top Yukawa
    dyt = fac * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 20.0) * g1**2)
    # 1-loop Higgs quartic (V = lam * (H^dag H)^2 + 1/2 lam_HS H^dag H S^2 + 1/4 lam_S S^4)
    # Standard real singlet contribution to beta_lam is + 1/2 * lam_HS^2 / (16 pi^2)
    dlam = fac * (
        24.0 * lam**2
        + 12.0 * lam * yt**2
        - 6.0 * yt**4
        - 3.0 * lam * (3.0 * g2**2 + 0.6 * g1**2)
        + (3.0 / 8.0) * (2.0 * g2**4 + (g2**2 + 0.6 * g1**2)**2)
        + 0.5 * lam_HS**2
    )
    # 1-loop portal & singlet quartic
    dlam_HS = fac * lam_HS * (
        12.0 * lam + 6.0 * lam_S + 4.0 * lam_HS + 6.0 * yt**2
        - 4.5 * g2**2 - 0.9 * g1**2
    )
    dlam_S = fac * (18.0 * lam_S**2 + 2.0 * lam_HS**2)
    return [dg1, dg2, dg3, dyt, dlam, dlam_HS, dlam_S]

def run_rge(lam_HS0=0.0, lam_S0=0.0, yt0=0.935, g3_0=1.164):
    # Approximate MS-bar SM couplings at mu = m_t = 172.57 GeV
    g1_0 = 0.4631
    g2_0 = 0.6483
    lam_0 = 0.1260
    y0 = [g1_0, g2_0, g3_0, yt0, lam_0, lam_HS0, lam_S0]
    sol = solve_ivp(rge_rhs, [t_min, t_max], y0, method='RK45', max_step=0.25, rtol=1e-8, atol=1e-10)
    lam_vals = sol.y[4]
    mu_vals = m_t0 * np.exp(sol.t)
    min_lam = float(np.min(lam_vals))
    lam_MP = float(lam_vals[-1])
    # Instability scale (first crossing below 0)
    inst_scale = None
    neg_idx = np.where(lam_vals < 0)[0]
    if len(neg_idx) > 0:
        i = neg_idx[0]
        if i > 0:
            # Linear interpolation in log(mu)
            t_cross = sol.t[i-1] + (0.0 - lam_vals[i-1]) * (sol.t[i] - sol.t[i-1]) / (lam_vals[i] - lam_vals[i-1])
            inst_scale = float(m_t0 * np.exp(t_cross))
        else:
            inst_scale = float(mu_vals[0])
    return min_lam, lam_MP, inst_scale

print("=== 3a. 1-Loop SM Baseline Instability Scale (lam_HS = 0) ===")
sm_tests = [
    ("yt0=0.930 (~m_t-0.5 GeV)", 0.930),
    ("yt0=0.935 (central m_t=172.57)", 0.935),
    ("yt0=0.940 (~m_t+0.5 GeV)", 0.940),
]
sm_results = []
for lbl, yt0 in sm_tests:
    min_lam, lam_MP, inst = run_rge(lam_HS0=0.0, yt0=yt0)
    sm_results.append({"case": lbl, "yt0": yt0, "min_lambda_H": round(min_lam, 5),
                       "lambda_H_at_MP": round(lam_MP, 5), "instability_scale_GeV": inst})
    print(f"  {lbl:34s}: min(lam_H)={min_lam:+.5f}, lam_H(M_P)={lam_MP:+.5f}, Lambda_I={inst:.2e} GeV" if inst else
          f"  {lbl:34s}: min(lam_H)={min_lam:+.5f}, lam_H(M_P)={lam_MP:+.5f}, STABLE")

print("\n=== 3b. Minimum lambda_HS(m_t) for Perturbative Stability up to M_P (yt0=0.935) ===")
lam_HS_min = brentq(lambda x: run_rge(lam_HS0=x, lam_S0=0.0, yt0=0.935)[0], 0.0, 0.5)
min_l, l_mp, _ = run_rge(lam_HS0=lam_HS_min, lam_S0=0.0, yt0=0.935)
print(f"  1-loop threshold: lambda_HS(m_t) >= {lam_HS_min:.4f} (min lam_H = {min_l:+.2e}, lam_H(M_P) = {l_mp:+.5f})")

# Check if UV threshold correction Delta lambda_H >= -min(lam_H) erases the requirement completely
min_lam_sm, lam_MP_sm, inst_sm = run_rge(lam_HS0=0.0, yt0=0.935)
delta_lam_uv_needed = -min_lam_sm
print(f"\n=== 3c. Non-Perturbative / UV Threshold Bypass ===")
print(f"  A single UV threshold shift Delta lambda_H(Lambda <= {inst_sm:.2e} GeV) >= +{delta_lam_uv_needed:.5f}")
print(f"  completely eliminates the EW stability bound on lambda_HS (allowing lambda_HS = 0 or freeze-in 1e-11!).")

out = {
    "sm_baseline": sm_results,
    "lambda_HS_min_1loop_yt0935": round(float(lam_HS_min), 4),
    "delta_lambda_H_UV_bypass": round(float(delta_lam_uv_needed), 5),
    "instability_scale_central_GeV": float(f"{inst_sm:.3e}") if inst_sm else None,
}
with open('/working_dir/c_534df380bcee3f49/w37_a10_rge_check.json', 'w') as f:
    json.dump(out, f, indent=2)
print("\nSaved w37_a10_rge_check.json")
