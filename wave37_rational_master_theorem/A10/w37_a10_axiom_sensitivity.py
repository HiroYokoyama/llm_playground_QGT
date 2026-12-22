#!/usr/bin/env python3
"""
Wave 37 Track A10 — Adversarial First-Principles Referee
Script 2: Axiom Engineering / Strawman Audit
  2a) A3 sensitivity: P-ACT-LB 1-sigma vs 2-sigma vs Planck18 (1-sigma & 2-sigma)
  2b) A6 sensitivity: K_max as a function of k_max in {3, 4, 5, 6, 7, 8}
  2c) A5 sensitivity: LZ 2024 "100% DM" (f_DM=1) vs "not overclosing" (f_DM<=1)
      and thermal freeze-out vs freeze-in scaling.
"""
import json
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

# ---------------------------------------------------------------------------
# 2a. Exact slow-roll observables across model space
# ---------------------------------------------------------------------------
def e_model_obs(N_star, alpha=1.0):
    b = np.sqrt(2.0 / (3.0 * alpha))
    def pot(c):
        x = np.exp(-b * c)
        V = (1.0 - x) ** 2
        Vp = 2.0 * b * x * (1.0 - x)
        Vpp = 2.0 * b**2 * x * (2.0 * x - 1.0)
        return V, Vp, Vpp
    chi_end = brentq(lambda c: 0.5 * (pot(c)[1] / pot(c)[0]) ** 2 - 1.0, 1e-4, 5.0)
    chi_star = brentq(lambda c: quad(lambda u: pot(u)[0] / pot(u)[1], chi_end, c, limit=200)[0] - N_star,
                      chi_end + 1e-3, 40.0)
    V, Vp, Vpp = pot(chi_star)
    eps = 0.5 * (Vp / V) ** 2
    eta = Vpp / V
    return float(1.0 - 6.0 * eps + 2.0 * eta), float(16.0 * eps)

def t_model_obs(N_star, alpha=1.0):
    b = 1.0 / np.sqrt(6.0 * alpha)
    def pot(c):
        th = np.tanh(b * c)
        sech2 = 1.0 / np.cosh(b * c) ** 2
        V = th ** 2
        Vp = 2.0 * b * th * sech2
        Vpp = 2.0 * b**2 * sech2 * (sech2 - 2.0 * th**2)
        return V, Vp, Vpp
    chi_end = brentq(lambda c: 0.5 * (pot(c)[1] / pot(c)[0]) ** 2 - 1.0, 1e-4, 10.0)
    chi_star = brentq(lambda c: quad(lambda u: pot(u)[0] / pot(u)[1], chi_end, c, limit=200)[0] - N_star,
                      chi_end + 1e-3, 50.0)
    V, Vp, Vpp = pot(chi_star)
    eps = 0.5 * (Vp / V) ** 2
    eta = Vpp / V
    return float(1.0 - 6.0 * eps + 2.0 * eta), float(16.0 * eps)

def monomial_obs(N_star, p):
    # Exact slow-roll: phi_end^2 = p^2/2, N = (phi_*^2 - phi_end^2)/(2p) => phi_*^2 = 2p*N + p^2/2
    n_s = 1.0 - (p + 2.0) / (2.0 * N_star + 0.5 * p)
    r = (4.0 * p) / (N_star + 0.25 * p)
    return float(n_s), float(r)

models_a3 = [
    ("Starobinsky R^2 (alpha=1)", lambda N: e_model_obs(N, 1.0)),
    ("Metric Higgs (alpha=1)", lambda N: e_model_obs(N, 1.0)),
    ("E-model alpha=0.1", lambda N: e_model_obs(N, 0.1)),
    ("E-model alpha=5", lambda N: e_model_obs(N, 5.0)),
    ("E-model alpha=10", lambda N: e_model_obs(N, 10.0)),
    ("E-model alpha=100", lambda N: e_model_obs(N, 100.0)),
    ("T-model alpha=0.1", lambda N: t_model_obs(N, 0.1)),
    ("T-model alpha=1", lambda N: t_model_obs(N, 1.0)),
    ("T-model alpha=5", lambda N: t_model_obs(N, 5.0)),
    ("T-model alpha=10", lambda N: t_model_obs(N, 10.0)),
    ("Monomial phi^(2/3)", lambda N: monomial_obs(N, 2.0/3.0)),
    ("Monomial phi^1", lambda N: monomial_obs(N, 1.0)),
    ("Monomial phi^(4/3)", lambda N: monomial_obs(N, 4.0/3.0)),
    ("Monomial phi^2", lambda N: monomial_obs(N, 2.0)),
]

# Define A3 bands + BK18 r < 0.036
bands = {
    "P-ACT-LB_1sig": (0.9709, 0.9777),  # 0.9743 +/- 0.0034
    "P-ACT-LB_2sig": (0.9675, 0.9811),
    "Planck18_1sig": (0.9607, 0.9691),  # 0.9649 +/- 0.0042
    "Planck18_2sig": (0.9565, 0.9733),
}

N_list = [50, 55, 60, 65]
a3_rows = []
band_summary = {b: {"total": 0, "pass_ns_only": 0, "pass_ns_and_r": 0} for b in bands}

for mname, fn in models_a3:
    for N in N_list:
        ns, r = fn(N)
        row = {"model": mname, "N_star": N, "n_s": round(ns, 5), "r": round(r, 5), "pass_BK18": r < 0.036}
        for bname, (lo, hi) in bands.items():
            ok_ns = (lo <= ns <= hi)
            ok_both = ok_ns and (r < 0.036)
            row[bname] = ok_both
            band_summary[bname]["total"] += 1
            if ok_ns:
                band_summary[bname]["pass_ns_only"] += 1
            if ok_both:
                band_summary[bname]["pass_ns_and_r"] += 1
        a3_rows.append(row)

# Also compute exact z-scores of Starobinsky R^2 against P-ACT-LB and Planck18
star_z = {}
for N in [50, 55, 60, 65, 67]:
    ns, r = e_model_obs(N, 1.0)
    z_pact = (ns - 0.9743) / 0.0034
    z_planck = (ns - 0.9649) / 0.0042
    star_z[str(N)] = {"n_s": round(ns, 5), "r": round(r, 5),
                      "z_vs_PACT_LB": round(z_pact, 2), "z_vs_Planck18": round(z_planck, 2)}

print("=== 2a. A3 Band Sensitivity (14 models x 4 N_* = 56 points) ===")
for bname, stats in band_summary.items():
    print(f"  {bname:14s}: n_s only = {stats['pass_ns_only']:2d}/{stats['total']} ({100*stats['pass_ns_only']/stats['total']:.1f}%), "
          f"n_s + r<0.036 = {stats['pass_ns_and_r']:2d}/{stats['total']} ({100*stats['pass_ns_and_r']/stats['total']:.1f}%)")

print("\n=== Starobinsky R^2 Exact Tension ===")
for N, d in star_z.items():
    print(f"  N*={N}: n_s={d['n_s']:.5f}, r={d['r']:.5f} | z(P-ACT-LB)={d['z_vs_PACT_LB']:+.2f} sigma | z(Planck18)={d['z_vs_Planck18']:+.2f} sigma")

# ---------------------------------------------------------------------------
# 2b. A6 Arbitrariness: K_max(k_max) for k_max in {3, 4, 5, 6, 7, 8}
# ---------------------------------------------------------------------------
# Representative EFT complexity vs max axioms satisfied (excluding A6 itself, then including A6)
# Each entry: (model_label, k_eff, axioms_A1_to_A5_passed, note)
# A1: Ghost-free/unitary, A2: EW stable, A3: P-ACT-LB 1-sigma, A4: r<0.036 & BBN, A5: LZ2024 DM
eft_catalog = [
    ("Pure Starobinsky R^2 (no DM/stab)", 1, 3, "Passes A1, A3(no), A4, so 3/5? Wait: A1, A4 = 2/5"),
    ("Starobinsky R^2 + Minimal Real Singlet (WIMP)", 4, 3, "A1, A2, A4 pass; fails A3 (n_s) & A5 (LZ2024)"),
    ("Starobinsky R^2 + Minimal Singlet (Higgs funnel)", 4, 4, "A1, A2(weak), A4, A5(tuned funnel) pass; fails A3"),
    ("Non-minimal Palatini Higgs + Singlet (alpha~1)", 5, 4, "A1, A2, A4, A5(funnel/FIMP-conflict) pass; fails A3"),
    ("Starobinsky R^2 + Kination (w=1) + Singlet", 6, 5, "A1, A2, A3(T_reh<=26GeV), A4, A5(decoupled/non-pert); hits 6/6 if k_max>=6"),
    ("Curvaton + Starobinsky R^2 + Singlet/DM", 6, 5, "A1, A2, A3(R_sig in [0.17,0.37]), A4, A5(curv/FIMP); hits 6/6 if k_max>=6"),
    ("PQ Axion + Starobinsky R^2 + Kination + Singlet", 7, 5, "All A1-A5 cleanly satisfied with NO funnel tuning! Hits 6/6 at k_max>=7"),
    ("Starobinsky + PBH (USR) + Singlet", 7, 4, "Fails A3 at CMB unless extra shift; hits 5/6"),
    ("Full Non-minimal R^2 + Curvaton + PQ Axion + Singlet", 8, 5, "Completely decoupled, zero tension across A1-A5; hits 6/6 at k_max>=8"),
]
# Fix first row count cleanly: Pure Starobinsky R^2 passes A1, A4 (2/5 -> 3/6 with A6)
eft_catalog[0] = ("Pure Starobinsky R^2 (no DM/stab)", 1, 2, "Passes A1, A4; fails A2, A3, A5")

kmax_table = []
print("\n=== 2b. A6 Sensitivity: K_max(k_max) (A1-A5 + A6[k_eff <= k_max]) ===")
for k_max in [3, 4, 5, 6, 7, 8]:
    best_score = 0
    best_model = ""
    for label, k_eff, a15, _ in eft_catalog:
        a6 = 1 if k_eff <= k_max else 0
        total = a15 + a6
        if total > best_score:
            best_score = total
            best_model = label
    kmax_table.append({"k_max": k_max, "K_max_out_of_6": best_score, "achieving_model": best_model})
    print(f"  k_max = {k_max}: K_max = {best_score}/6  ({best_model})")

# ---------------------------------------------------------------------------
# 2c. A5 Conflation: Higgs-Portal Real Singlet DM (LZ 2024 vs Omega_S h^2)
# ---------------------------------------------------------------------------
# High-mass analytic formula (m_S >> m_h, m_W, m_Z, m_t):
#   Annihilation into W+W- (2), ZZ (1), hh (1) => 4 effective scalar degrees of freedom
#   <sigma v> = lambda_HS^2 / (4 * pi * m_S^2)   [exact Goldstone equivalence limit: v_h^2 cancel!]
#   More carefully, for L = -1/2 * lambda_HS * H^dag H * S^2:
#     S S -> h h: |M|^2 = lambda_HS^2  (factor 1/2 for identical final states)
#     S S -> W+ W-: 2 * (1/2) * lambda_HS^2  (via Goldstones G+ G-)
#     S S -> Z Z:   (1/2) * lambda_HS^2      (via Goldstone G0 G0)
#     Total <sigma v> = (1/2) * (4) * lambda_HS^2 / (32 * pi * m_S^2) = lambda_HS^2 / (16 * pi * m_S^2)
#   Check standard Cline et al. (2013) Eq. (2.2):
#     (sigma v)_{hh+WW+ZZ} = lambda_HS^2 / (16*pi*m_S^2)  [with portal term -lambda_HS/2 H^dag H S^2!]
#     Let's double check! For 1 complex doublet (4 real scalars phi_i):
#     L = -1/4 * lambda_HS * S^2 * sum_{i=1}^4 phi_i^2 => Feynman rule for S S phi_i phi_i = -i lambda_HS
#     (if L = -1/2 lambda_HS H^dag H S^2 = -1/4 lambda_HS S^2 (h^2+G0^2+2G+G-)).
#     Per real scalar i: sigma v_i = (1/2) * lambda_HS^2 / (32 * pi * m_S^2) (identical final state 1/2).
#     Sum over 4 real scalars => total sigma v = lambda_HS^2 / (16 * pi * m_S^2)!
#   Relic density: Omega_S h^2 ~ 3e-27 cm^3/s / <sigma v> * 0.12
#   Spin-independent cross section:
#     sigma_SI = (lambda_HS^2 * f_N^2 / (4 * pi)) * (mu_N^2 * m_N^2) / (m_h^4 * m_S^2)
#   Notice that BOTH <sigma v> and sigma_SI scale as (lambda_HS / m_S)^2!
#   THEREFORE, at m_S >> m_h, f_DM * sigma_SI = (Omega_S h^2 / 0.12) * sigma_SI is INDEPENDENT OF (lambda_HS, m_S)!

f_N = 0.30          # Higgs-nucleon coupling (standard central value)
m_N = 0.9389        # Nucleon mass in GeV
m_h = 125.25        # Higgs mass in GeV
GeV2_to_cm2 = 3.89379e-28
GeV2_to_cm3s = 1.16733e-17  # 1 GeV^-2 * c = 1.167e-17 cm^3/s
sigv_canonical = 2.2e-26    # cm^3/s for Omega h^2 = 0.12 (Steigman et al. high-mass real scalar)

def sig_v_high_mass(m_S, lam_HS):
    return (lam_HS ** 2 / (16.0 * np.pi * m_S ** 2)) * GeV2_to_cm3s

def sigma_SI_cm2(m_S, lam_HS):
    mu_N = (m_N * m_S) / (m_N + m_S)
    sig_GeV2 = (lam_HS ** 2 * f_N ** 2 / (4.0 * np.pi)) * (mu_N ** 2 * m_N ** 2) / (m_h ** 4 * m_S ** 2)
    return sig_GeV2 * GeV2_to_cm2

# Approximate LZ 2024 90% CL upper limit curve (cm^2) at high mass:
# ~ 2.2e-48 cm^2 at 40 GeV, scaling linearly as ~ 2.2e-48 * (m_S / 40) * ~1.3?
# More accurately: LZ 2024 (arXiv:2410.17036) reaches ~2.2e-48 at 40 GeV, ~4e-47 at 1 TeV, ~4e-46 at 10 TeV.
def lz2024_limit_approx(m_S):
    return 4.0e-47 * (m_S / 1000.0)

a5_rows = []
print("\n=== 2c. A5 High-Mass Scaling Check (Thermal Freeze-Out Higgs Portal) ===")
print(f"{'m_S [GeV]':>10s} {'lam_100%':>10s} {'sigSI_100%':>12s} {'LZ2024':>12s} {'lam_10%':>10s} {'fDM*sigSI':>12s} {'Ratio/LZ':>10s}")
for m_S in [500, 1000, 2000, 5000, 10000, 20000]:
    # Solve for lam_HS giving Omega h^2 = 0.12 (f_DM = 1)
    lam_100 = np.sqrt(sigv_canonical * 16.0 * np.pi * m_S**2 / GeV2_to_cm3s)
    sig_100 = sigma_SI_cm2(m_S, lam_100)
    # Solve for lam_HS giving Omega h^2 = 0.012 (f_DM = 0.1)
    lam_10 = lam_100 * np.sqrt(10.0)
    sig_10_eff = 0.1 * sigma_SI_cm2(m_S, lam_10)
    lz = lz2024_limit_approx(m_S)
    a5_rows.append({
        "m_S_GeV": m_S,
        "lam_HS_f1": round(float(lam_100), 4),
        "sigma_SI_f1_cm2": float(f"{sig_100:.3e}"),
        "LZ2024_approx_cm2": float(f"{lz:.3e}"),
        "lam_HS_f01": round(float(lam_10), 4),
        "fDM_x_sigma_SI_cm2": float(f"{sig_10_eff:.3e}"),
        "ratio_to_LZ2024": round(float(sig_10_eff / lz), 3),
        "survives_LZ2024_high_mass": bool(sig_10_eff <= lz)
    })
    print(f"{m_S:10d} {lam_100:10.4f} {sig_100:12.3e} {lz:12.3e} {lam_10:10.4f} {sig_10_eff:12.3e} {sig_10_eff/lz:10.3f}")

# Find exact mass where thermal freeze-out product f_DM * sigma_SI drops below LZ2024
m_cross = brentq(lambda m: sigma_SI_cm2(m, np.sqrt(sigv_canonical * 16.0 * np.pi * m**2 / GeV2_to_cm3s)) - lz2024_limit_approx(m),
                 500.0, 50000.0)
print(f"\nHigh-mass crossover where LZ2024 stops excluding thermal singlet WIMP: m_S >= {m_cross:.0f} GeV (~{m_cross/1000:.2f} TeV)")
print("NOTE: Above ~3-4 TeV, lam_HS >= 1.0 enters strong coupling / non-perturbative unitarity; ALSO f_DM * sigma_SI is INVARIANT under changing f_DM!")

out = {
    "a3_band_summary": band_summary,
    "starobinsky_z_scores": star_z,
    "a6_kmax_table": kmax_table,
    "a5_high_mass_table": a5_rows,
    "a5_high_mass_crossover_GeV": round(float(m_cross), 1),
}
with open('/working_dir/c_534df380bcee3f49/w37_a10_axiom_sensitivity.json', 'w') as f:
    json.dump(out, f, indent=2)

with open('/working_dir/c_534df380bcee3f49/w37_a10_a3_scan.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=a3_rows[0].keys())
    writer.writeheader()
    writer.writerows(a3_rows)

print("\nSaved w37_a10_axiom_sensitivity.json and w37_a10_a3_scan.csv")
