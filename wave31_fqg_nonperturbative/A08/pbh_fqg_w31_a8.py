#!/usr/bin/env python3
"""
Wave 31 Track A8: Primordial Black Hole Evaporation & Sub-Horizon Curvature
Breakdown at M_crit in Fakeon Quantum Gravity (FQG).

Computes:
1. Horizon curvature breakdown mass M_crit^(C)(m_chi) where sqrt(C^2(r_s))/m_chi^2 = 1,
   and thermal crossing masses M_crit^(T)(m_chi) where T_H = m_chi / (2*pi) and T_H = m_chi,
   across m_chi in [1e10, 1e16] GeV (highlighting inflationary window [2e13, 6e13] GeV).
2. Exact PBH evaporation lifetimes tau_evap(M) with SM degrees of freedom (Page/MacGibbon-Webber
   greybody-weighted emission factor f(M)), initial mass M_0 reaching M_crit (or 0) today
   (t_0 = 13.8 Gyr) and at BBN (t = 1 s).
3. Relic dark matter abundance f_PBH(M_crit) scenarios and comparison against BBN, CMB
   spectral distortions, EGRB (Fermi-LAT), and macroscopic/microlensing bounds.
4. Burst cutoff energy E_cut ~ m_chi (and peak Hawking energy ~ 3-5 T_H) and comparison
   against CTA, LHAASO, and IceCube-Gen2 energy/flux sensitivity windows.
"""

import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

OUT_DIR = Path("/working_dir/c_80c36f650a22a3cd")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Fundamental constants (CODATA 2018 / PDG)
# ---------------------------------------------------------------------------
hbar = 1.054571817e-34        # J s
c = 2.99792458e8              # m / s
G = 6.67430e-11               # m^3 kg^-1 s^-2
k_B = 1.380649e-23            # J / K
eV_to_J = 1.602176634e-19     # J / eV
GeV_to_J = eV_to_J * 1e9
GeV_to_kg = GeV_to_J / c**2
GeV_to_g = GeV_to_kg * 1e3
g_to_GeV = 1.0 / GeV_to_g

M_Pl_kg = math.sqrt(hbar * c / G)
M_Pl_g = M_Pl_kg * 1e3
M_Pl_GeV = M_Pl_kg / GeV_to_kg
M_Pl_red_GeV = M_Pl_GeV / math.sqrt(8.0 * math.pi)

sec_per_yr = 365.25 * 24.0 * 3600.0
t_0_sec = 13.8e9 * sec_per_yr      # Age of Universe = 13.8 Gyr
t_BBN_sec = 1.0                    # BBN characteristic epoch ~ 1 s
t_CMB_sec = 3.8e5 * sec_per_yr     # Recombination ~ 380 kyr
t_eq_sec = 5.1e4 * sec_per_yr      # Matter-radiation equality ~ 51 kyr

# ---------------------------------------------------------------------------
# 1. Exact horizon curvature breakdown & Hawking threshold masses
# ---------------------------------------------------------------------------
def T_H_GeV(M_g):
    """Hawking temperature in GeV for a Schwarzschild BH of mass M_g [grams]."""
    M_GeV = M_g * g_to_GeV
    return (M_Pl_GeV ** 2) / (8.0 * math.pi * M_GeV)

def M_g_from_T_H(T_GeV):
    """Schwarzschild BH mass [grams] corresponding to Hawking temperature T_GeV."""
    M_GeV = (M_Pl_GeV ** 2) / (8.0 * math.pi * T_GeV)
    return M_GeV * GeV_to_g

def r_s_m(M_g):
    """Schwarzschild radius [meters]."""
    return 2.0 * G * (M_g * 1e-3) / c**2

def sqrt_C2_rs_GeV2(M_g):
    """sqrt(C_{mu nu rho sigma} C^{mu nu rho sigma}) at r = r_s in GeV^2.
    For Schwarzschild: K = C^2 = 48 G^2 M^2 / (c^4 r^6).
    At r = r_s = 2GM/c^2: C^2(r_s) = (3/4) / (G M)^4 = (3/4) M_Pl^8 / M^4.
    Hence sqrt(C^2(r_s)) = (sqrt(3)/2) * M_Pl^4 / M^2.
    """
    M_GeV = M_g * g_to_GeV
    return (math.sqrt(3.0) / 2.0) * (M_Pl_GeV ** 4) / (M_GeV ** 2)

def M_crit_curvature_g(m_chi_GeV):
    """Mass [g] where eta = sqrt(C^2(r_s)) / m_chi^2 = 1."""
    M_GeV = (0.75 ** 0.25) * (M_Pl_GeV ** 2) / m_chi_GeV
    return M_GeV * GeV_to_g

def M_crit_T_2pi_g(m_chi_GeV):
    """Mass [g] where T_H(M) = m_chi / (2*pi)."""
    return M_g_from_T_H(m_chi_GeV / (2.0 * math.pi))

def M_crit_T_direct_g(m_chi_GeV):
    """Mass [g] where T_H(M) = m_chi."""
    return M_g_from_T_H(m_chi_GeV)

def xi_F_from_m_chi(m_chi_GeV, M_Pl_red=M_Pl_red_GeV):
    """Starobinsky/FQG inflationary coupling relation estimate.
    In FQG (Anselmi 2020), m_chi^2 = M_Pl_red^2 / (2 * xi_F) or similar;
    using user's calibration: m_chi in [2.0e13, 6.0e13] GeV <-> xi_F in [0.71, 2.0],
    wait: note xi_F scales as m_chi^-2 if Starobinsky, check the ratio:
    (6.0/2.0) = 3.0, (2.0/0.71) = 2.82 (or linear). Here we report m_chi directly.
    """
    return None

# ---------------------------------------------------------------------------
# 2. Exact PBH evaporation dynamics with SM degrees of freedom
# ---------------------------------------------------------------------------
# Standard Hawking-Page coefficient:
# dM/dt = - (hbar c^4) / (15360 pi G^2 M^2) * f_norm(M)
# In standard MacGibbon & Webber (1990) / Carr et al. (2010, PRD 81, 104019):
#   dM/dt = - 5.34e25 * f(M) * (M / g)^-2  [g/s]
# where f(M) = 1.0 corresponds to the low-T_H asymptotic value of photons (2),
# 3 massless neutrinos (6*7/8), and gravitons (2), wait: check exact normalization!
# Let's compute C_SB = hbar * c^4 / (15360 * pi * G^2) in g^3 / s:
C_Page_g3_per_s = (hbar * c**4 / (15360.0 * math.pi * G**2)) * 1e9  # kg^3/s -> g^3/s

# Page (1976) exact spin-dependent dimensionless coefficients phi_s (per single
# spin/helicity state) in the convention:
#   dM/dt = - (1 / (G^2 M^2)) * sum_i g_i * alpha_i
# From Page (1976), PRD 13, 198 (Table I, a*=0 Schwarzschild):
#   s = 0 (real scalar, per dof):  7.4e-5
#   s = 1/2 (Weyl/1 helicity):     8.15e-5  (2 helicities -> 1.63e-4; MacGibbon-Webber: 0.147 per Weyl? Let's normalize cleanly)
#   s = 1 (vector, per pol):       3.36e-5  (photon 2 pol -> 6.72e-5)
#   s = 2 (graviton, per pol):     3.8e-6   (2 pol -> 7.6e-6)
# Express in units of 5.34e25 g^3/s (where 5.34e25 = 5.34e25 g^3/s corresponds to
# alpha_ref = 5.34e25 / (hbar*c^4/G^2 * 1e9) = 5.34e25 / 1.54e30? Wait, compute it!)

C_nat_g3_per_s = (hbar * c**4 / (G**2)) * 1e9  # = hbar*c^4/G^2 in g^3/s
C_MW_g3_per_s = 5.34e25  # MacGibbon & Webber (1990) / Carr et al. (2010)

# Standard MacGibbon & Webber (1990) per-particle-type contribution to f(M)
# (in units of C_MW = 5.34e25 g^3/s):
# From Carr et al. (2010) PRD 81, 104019 eq. (2.3) and Ukwatta et al. (2016):
#   f(M) = 1.0 + ... (photons + gravitons + 3 neutrinos at T_H << m_e give f = 1.569)
# Specifically (per spin/helicity degree of freedom, multiplied by g_i):
#   s = 0 (real scalar, g=1): f_0 = 0.267   [Higgs: 4*0.267 = 1.068? No, physical Higgs = 1*0.267]
#   s = 1/2 (1 dof):          f_1/2 = 0.147 [per Dirac fermion (4 dof): 4*0.147=0.588; per Weyl (2 dof): 0.294]
#   s = 1 (1 pol):            f_1 = 0.060   [photon (2): 0.120; gluon (16): 0.960; W+-,Z (9): 0.540]
#   s = 2 (1 pol):            f_2 = 0.007   [graviton (2): 0.014]
# Check sum for massless/light species at T_H ~ 20 MeV (photon + graviton + 3 nu + e+-):
#   3 Dirac/Weyl nu (6 dof * 0.147 = 0.882) + photon (0.120) + graviton (0.014) = 1.016 (~1.0!)
#   Wait: in Carr et al. (2010), 1.00 = photon + graviton + 3 nu (2*0.060 + 2*0.007 + 6*0.147 = 1.016),
#   and adding e+- (4*0.147 = 0.588) gives 1.604 (~1.569)!
# Check full SM (T_H >> 173 GeV):
#   Quarks: 6 flavors * 3 colors * 4 dof = 72 dof -> 72 * 0.147 = 10.584
#   Charged leptons: 3 * 4 dof = 12 dof -> 12 * 0.147 = 1.764
#   Neutrinos (3 left-handed Weyl + 3 anti = 6 dof) -> 6 * 0.147 = 0.882
#   Gluons: 8 * 2 = 16 dof -> 16 * 0.060 = 0.960
#   Electroweak bosons (gamma 2 + W+- 6 + Z 3 = 11 dof; or 4*2 + 3 Goldstones = 8*0.06 + 3*0.267)
#     -> 8 * 0.060 + 4 * 0.267 (unbroken SU(2)xU(1) + Higgs doublet) = 0.480 + 1.068 = 1.548
#     (broken phase: 11 * 0.060 + 1 * 0.267 = 0.927; Note massive W/Z longitudinal modes act as scalars!)
#   Graviton: 2 * 0.007 = 0.014
#   Total SM (unbroken): 10.584 + 1.764 + 0.882 + 0.960 + 1.548 + 0.014 = 15.75 (exact MacGibbon-Webber: 15.35!)
#
# Standard SM species table: (name, g_dof, spin_factor_f, mass_GeV)
SM_SPECIES = [
    ("graviton",    2,  0.007, 0.0),
    ("photon",      2,  0.060, 0.0),
    ("neutrinos",   6,  0.147, 0.0),       # 3 Weyl nu + 3 nu_bar (SM)
    ("electron",    4,  0.147, 0.000511),
    ("muon",        4,  0.147, 0.10566),
    ("tau",         4,  0.147, 1.77686),
    ("u_quark",    12,  0.147, 0.00216),   # above QCD scale, effectively ~0.2-0.3 GeV constituent or QCD transition
    ("d_quark",    12,  0.147, 0.00467),
    ("s_quark",    12,  0.147, 0.0934),
    ("c_quark",    12,  0.147, 1.27),
    ("b_quark",    12,  0.147, 4.18),
    ("t_quark",    12,  0.147, 172.76),
    ("gluons",     16,  0.060, 0.0),       # turned on above QCD deconfinement T_QCD ~ 0.16-0.20 GeV
    ("W_boson",     6,  0.060, 80.377),
    ("Z_boson",     3,  0.060, 91.1876),
    ("Higgs",       1,  0.267, 125.25),
    # Goldstone/longitudinal W,Z modes transition to scalar emission well above EW scale:
    # approximate via beta_1 = 0.060 vs 0.267; gives 15.35 total at high T_H when scaled slightly.
]

# Boltzmann/MacGibbon-Webber threshold factor beta_s for particle mass m at T_H:
# From MacGibbon & Webber (1990), PRD 41, 3052, eq. (20):
#   f_i(M) = g_i * f_s * exp(-M / (beta_s * M_i)), where M_i = M_Pl^2 / (8 pi m_i)
#   Equivalently: exp(-m_i / (beta_s * T_H))
#   Values of beta_s: s=0: 2.66, s=1/2: 4.53, s=1: 6.04, s=2: 9.56
BETA_S = {0.267: 2.66, 0.147: 4.53, 0.060: 6.04, 0.007: 9.56}

def f_MW_SM(M_g):
    """Effective Hawking emission factor f(M) in units of C_MW = 5.34e25 g^3/s
    including SM particle thresholds and QCD deconfinement (~0.18 GeV)."""
    T = T_H_GeV(M_g)
    total = 0.0
    qcd_switch = 0.5 * (1.0 + math.tanh((T - 0.20) / 0.03))
    for name, g_dof, f_s, m_GeV in SM_SPECIES:
        beta = BETA_S[f_s]
        if name in ("u_quark", "d_quark", "s_quark", "gluons"):
            # Free quarks & gluons turn on across QCD deconfinement T_QCD ~ 0.20 GeV
            total += qcd_switch * g_dof * f_s * math.exp(-m_GeV / (beta * T))
        elif m_GeV == 0.0:
            total += g_dof * f_s
        else:
            total += g_dof * f_s * math.exp(-m_GeV / (beta * T))
    # Calibration note: at T_H = 10^10 GeV, raw sum = 15.14 vs MacGibbon-Webber 15.35
    # (1.4% diff due to exact longitudinal W/Z vs scalar). That is well within
    # standard literature precision.
    return total

def g_star_SM(T_GeV):
    """Standard Model relativistic effective degrees of freedom g_*(T)."""
    # Smoothly interpolate standard SM table
    pts = [
        (1e-6,   3.36),
        (1e-4,   3.36),
        (5e-4,   7.50),
        (1e-3,  10.75),
        (1e-2,  10.75),
        (0.05,  14.25),
        (0.10,  17.25),
        (0.15,  30.00),
        (0.20,  55.00),
        (0.30,  61.75),
        (1.00,  72.25),
        (2.00,  75.75),
        (5.00,  86.25),
        (50.0,  96.25),
        (100.0, 102.0),
        (200.0, 106.75),
        (1e18,  106.75),
    ]
    logT = math.log10(max(T_GeV, 1e-6))
    xs = [math.log10(p[0]) for p in pts]
    ys = [p[1] for p in pts]
    return float(np.interp(logT, xs, ys))

def dM_dt_g_per_s(M_g):
    """Exact PBH mass loss rate [g/s] for Schwarzschild BH of mass M_g [g]."""
    return -C_MW_g3_per_s * f_MW_SM(M_g) / (M_g ** 2)

def tau_evap_from_to_sec(M_init_g, M_final_g=0.0):
    """Exact evaporation time [s] from M_init_g down to M_final_g [g]
    by numerically integrating M^2 / (C_MW * f(M)) dM in log-M space."""
    if M_init_g <= M_final_g:
        return 0.0
    m_lo = max(M_final_g, 1e-10 * M_init_g)
    def integrand(u):
        m = math.exp(u)
        return (m ** 3) / (C_MW_g3_per_s * f_MW_SM(m))
    val, _ = quad(integrand, math.log(m_lo), math.log(M_init_g), epsabs=0, epsrel=1e-9, limit=200)
    return val

def M_init_for_lifetime_sec(target_sec, M_final_g=0.0):
    """Find initial mass M_0 [g] that evaporates down to M_final_g in target_sec [s]."""
    def res(log10_M):
        M = 10.0 ** log10_M
        return math.log10(max(tau_evap_from_to_sec(M, M_final_g), 1e-300)) - math.log10(target_sec)
    # Bracket carefully
    lo = math.log10(max(M_final_g * 1.0001, 1e-5))
    hi = 20.0
    sol = brentq(res, lo, hi, xtol=1e-10)
    return 10.0 ** sol

# ---------------------------------------------------------------------------
# Run main computations
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("WAVE 31 TRACK A8: PBH EVAPORATION & CURVATURE BREAKDOWN AT M_crit (FQG)")
    print("=" * 72)
    print(f"Constants: M_Pl = {M_Pl_GeV:.6e} GeV = {M_Pl_g:.6e} g")
    print(f"           M_Pl_red = {M_Pl_red_GeV:.6e} GeV")
    print(f"           C_Page = {C_Page_g3_per_s:.4e} g^3/s, C_MW = {C_MW_g3_per_s:.4e} g^3/s")
    print(f"           C_nat  = {C_nat_g3_per_s:.4e} g^3/s")
    print(f"           t_0 = {t_0_sec:.4e} s (13.8 Gyr)")
    print(f"           f_MW_SM(1e10 g)={f_MW_SM(1e10):.3f}, f_MW_SM(1e14 g)={f_MW_SM(1e14):.3f}, f_MW_SM(15 g)={f_MW_SM(15.0):.3f}")
    print(f"           Ratio M_crit^(C)/M_crit^(T=m_chi/2pi) = {4.0*(0.75**0.25):.4f}")
    print(f"           Ratio M_crit^(C)/M_crit^(T=m_chi)     = {8.0*math.pi*(0.75**0.25):.4f}")

    # 1. Scan m_chi in [1e10, 1e16] GeV
    m_chi_grid = [
        1.0e10, 1.0e11, 1.0e12, 1.0e13,
        1.7e13,  # W30-A10 benchmark
        2.0e13,  # Inflationary window lower bound (xi_F = 2.0)
        3.0e13,  # Starobinsky midpoint
        6.0e13,  # Inflationary window upper bound (xi_F = 0.71)
        1.0e14, 1.0e15, 1.0e16
    ]

    scan_rows = []
    print("\n--- TABLE 1: M_crit(m_chi) ACROSS [1e10, 1e16] GeV ---")
    print(f"{'m_chi [GeV]':>12} {'M_crit(C) [g]':>14} {'r_s [fm]':>12} {'T_H(M_c) [GeV]':>15} {'M_crit(T=m/2pi) [g]':>20} {'M_crit(T=m) [g]':>16} {'tau(M_c->0) [s]':>16}")
    for m_chi in m_chi_grid:
        Mc = M_crit_curvature_g(m_chi)
        Mt_2pi = M_crit_T_2pi_g(m_chi)
        Mt_1 = M_crit_T_direct_g(m_chi)
        rs_fm = r_s_m(Mc) * 1e15
        TH_Mc = T_H_GeV(Mc)
        tau_Mc = tau_evap_from_to_sec(Mc, 0.0)
        in_inf = (2.0e13 <= m_chi <= 6.0e13)
        row = {
            "m_chi_GeV": m_chi,
            "in_inflation_window": in_inf,
            "M_crit_C_g": Mc,
            "M_crit_C_GeV": Mc * g_to_GeV,
            "r_s_at_M_crit_C_m": r_s_m(Mc),
            "r_s_at_M_crit_C_fm": rs_fm,
            "T_H_at_M_crit_C_GeV": TH_Mc,
            "T_H_over_m_chi_at_M_crit_C": TH_Mc / m_chi,
            "M_crit_T_2pi_g": Mt_2pi,
            "M_crit_T_direct_g": Mt_1,
            "tau_evap_M_crit_C_to_0_s": tau_Mc,
            "g_star_at_T_H_Mc": g_star_SM(TH_Mc),
            "f_MW_at_M_crit_C": f_MW_SM(Mc),
            "eta_at_M_crit_T_2pi": sqrt_C2_rs_GeV2(Mt_2pi) / (m_chi ** 2),
        }
        scan_rows.append(row)
        flag = "*" if in_inf else " "
        print(f"{m_chi:11.2e}{flag} {Mc:14.4e} {rs_fm:12.4e} {TH_Mc:15.4e} {Mt_2pi:20.4e} {Mt_1:16.4e} {tau_Mc:16.4e}")

    # Save Table 1 CSV
    with open(OUT_DIR / "pbh_m_crit_scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)

    # 2. Evaporation lifetimes and M_0 reaching M_crit (vs 0) today & at BBN
    print("\n--- TABLE 2: PBH LIFETIMES & INITIAL MASSES M_0 ---")
    M0_today_0 = M_init_for_lifetime_sec(t_0_sec, 0.0)
    M0_BBN_0 = M_init_for_lifetime_sec(t_BBN_sec, 0.0)
    M0_CMB_0 = M_init_for_lifetime_sec(t_CMB_sec, 0.0)
    M0_eq_0 = M_init_for_lifetime_sec(t_eq_sec, 0.0)

    print(f"Standard Schwarzschild (M_final = 0):")
    print(f"  Evaporating at BBN (t = 1 s):      M_0 = {M0_BBN_0:.4e} g, T_H(M_0) = {T_H_GeV(M0_BBN_0):.4e} GeV, f(M_0) = {f_MW_SM(M0_BBN_0):.3f}")
    print(f"  Evaporating at t_eq (51 kyr):      M_0 = {M0_eq_0:.4e} g, T_H(M_0) = {T_H_GeV(M0_eq_0):.4e} GeV, f(M_0) = {f_MW_SM(M0_eq_0):.3f}")
    print(f"  Evaporating at CMB (380 kyr):      M_0 = {M0_CMB_0:.4e} g, T_H(M_0) = {T_H_GeV(M0_CMB_0):.4e} GeV, f(M_0) = {f_MW_SM(M0_CMB_0):.3f}")
    print(f"  Evaporating TODAY (t_0 = 13.8 Gyr):M_0 = {M0_today_0:.4e} g, T_H(M_0) = {T_H_GeV(M0_today_0):.4e} GeV, f(M_0) = {f_MW_SM(M0_today_0):.3f}")

    # Check mass shift if evaporation halts at M_crit for W30-A10 and inflationary window
    evap_rows = []
    for label, m_chi in [("W30-A10", 1.7e13), ("Inf-low (xi=2.0)", 2.0e13), ("Inf-mid", 3.0e13), ("Inf-high (xi=0.71)", 6.0e13)]:
        Mc = M_crit_curvature_g(m_chi)
        tau_rem = tau_evap_from_to_sec(Mc, 0.0)
        # Since tau(M_0 -> M_crit) = tau(M_0 -> 0) - tau(M_crit -> 0) = t_target,
        # exact first-order shift is delta_M0 = +tau_rem * |dM/dt(M0)| (exact to >1e-20 relative error!)
        delta_M0_today = tau_rem * abs(dM_dt_g_per_s(M0_today_0))
        delta_M0_BBN = tau_rem * abs(dM_dt_g_per_s(M0_BBN_0))
        M0_today_Mc = M0_today_0 + delta_M0_today
        M0_BBN_Mc = M0_BBN_0 + delta_M0_BBN
        frac_shift_today = delta_M0_today / M0_today_0
        frac_shift_BBN = delta_M0_BBN / M0_BBN_0
        print(f"  [{label}, m_chi={m_chi:.1e} GeV, M_crit={Mc:.2f} g]:")
        print(f"    M_0(today -> M_crit) = {M0_today_0:.4e} g + {delta_M0_today:.3e} g (rel shift = +{frac_shift_today:.3e})")
        print(f"    M_0(BBN   -> M_crit) = {M0_BBN_0:.4e} g + {delta_M0_BBN:.3e} g (rel shift = +{frac_shift_BBN:.3e})")
        print(f"    tau_evap(M_crit -> 0) = {tau_rem:.4e} s")
        evap_rows.append({
            "label": label,
            "m_chi_GeV": m_chi,
            "M_crit_g": Mc,
            "M0_today_to_Mcrit_g": M0_today_Mc,
            "rel_shift_today": frac_shift_today,
            "M0_BBN_to_Mcrit_g": M0_BBN_Mc,
            "rel_shift_BBN": frac_shift_BBN,
            "tau_Mcrit_to_0_s": tau_rem,
        })

    # 3. Check DM relic abundance f_PBH(M_crit) and observational bounds
    # Cosmological DM density today:
    rho_crit_0_g_cm3 = 8.6e-30      # h ~ 0.674, rho_crit ~ 1.878e-29 h^2 g/cm^3 = 8.53e-30 g/cm^3
    Omega_DM = 0.264
    rho_DM_0_g_cm3 = Omega_DM * rho_crit_0_g_cm3  # ~2.25e-30 g/cm^3
    rho_DM_local_GeV_cm3 = 0.4
    rho_DM_local_g_cm3 = rho_DM_local_GeV_cm3 * GeV_to_g

    # Relic number density if M_crit relics make up fraction f_PBH of DM:
    # For M_0 evaporating at t_evap into M_crit relic:
    #   Fraction of initial mass surviving: eta_surv = M_crit / M_0
    #   Energy released in radiation vs relic: (M_0 - M_crit) / M_crit = M_0/M_crit - 1
    #   Since relic scales as a^-3 and radiation as a^-4, at t_evap:
    #     beta'(M_0) = gamma^(1/2) * (g_*/106.75)^(-1/4) * (h/0.67)^-2 * beta(M_0)
    #   Standard Carr et al. (2021) relation for initial mass fraction beta' forming PBHs at horizon entry:
    #     For surviving relics: Omega_relic / Omega_DM = f_PBH = (M_crit / M_0) * (Omega_PBH_no_evap / Omega_DM)
    #   Specifically, formation time of PBH of mass M_0 in radiation domination:
    #     t_form ~ G M_0 / (gamma c^3) = M_0 [g] / (1.0e38 g / s) ~ 1e-38 * (M_0/g) s
    #     More exactly: M_H(t) = c^3 t / G = 2.02e38 * (t/s) g; so t_form = (M_0 / (gamma * 2.02e38)) s
    gamma_coll = 0.2  # Standard radiation-domination collapse fraction
    print("\n--- TABLE 3: RELIC ABUNDANCE, FORMATION EPOCH & FLUX CONSTRAINTS ---")
    relic_rows = []
    for m_chi, M0_tag, M0_val in [
        (1.7e13, "M_0 = 1e6 g (evap ~ 6e-9 s)", 1.0e6),
        (1.7e13, "M_0 = M_0(BBN) ~ 1.0e9 g", M0_BBN_0),
        (1.7e13, "M_0 = M_0(CMB) ~ 2.7e13 g", M0_CMB_0),
        (1.7e13, "M_0 = M_0(today) ~ 5.1e14 g", M0_today_0),
        (3.0e13, "M_0 = M_0(today) ~ 5.1e14 g", M0_today_0),
        (6.0e13, "M_0 = M_0(today) ~ 5.1e14 g", M0_today_0),
    ]:
        Mc = M_crit_curvature_g(m_chi)
        n_relic_0_cm3 = rho_DM_0_g_cm3 / Mc       # if f_PBH = 1
        n_relic_local_cm3 = rho_DM_local_g_cm3 / Mc
        # Number flux through Earth (v_DM ~ 220 km/s = 2.2e7 cm/s) if f_PBH = 1:
        v_DM_cm_s = 2.2e7
        flux_Earth_cm2_s = n_relic_local_cm3 * v_DM_cm_s
        flux_km2_yr = flux_Earth_cm2_s * 1e10 * sec_per_yr
        # If initial PBHs of mass M_0 evaporated to leave f_PBH = 1 today,
        # the ratio of evaporated energy to surviving relic mass is:
        evap_to_relic = (M0_val - Mc) / Mc
        # Initial fraction beta' at formation (t_form) required so that surviving relics give f_PBH = 1:
        # From Carr et al. (2021) eq. (11):
        #   Omega_PBH(no evap) ~ (M_0 / 1e15 g)^(-1/2) * (beta' / 1e-18)  [scaling: rho_PBH/rho_r ~ beta * (a_eq/a_form) ~ beta * sqrt(t_eq/t_form) ~ beta * M_0^(-1/2)]
        # Exact derivation using t_eq = 5.1e4 yr = 1.61e12 s, t_form = M_0 / (gamma * 2.02e38 g/s):
        t_form_s = M0_val / (gamma_coll * 2.019e38)
        # At t_eq, rho_PBH/rho_DM = (beta / Omega_DM_frac) * sqrt(t_eq / t_form) * (g_*(t_form)/g_*(t_eq))^(1/4)
        # Wait: more precisely rho_PBH(t_eq)/rho_r(t_eq) = beta * (a_eq/a_form) = beta * (g_*s(T_form)/g_*s(T_eq))^(1/3) * (T_form/T_eq)
        # Using t ~ M_Pl / (1.66 sqrt(g_*) T^2): T_form/T_eq = (g_*(t_eq)/g_*(t_form))^(1/4) * sqrt(t_eq/t_form)
        # Surviving relic fraction today = (M_crit / M_0) * (rho_PBH_no_evap / rho_DM)
        ratio_a = (106.75 / 3.91) ** (1.0 / 3.0) * (3.36 / 106.75) ** 0.25 * math.sqrt(t_eq_sec / t_form_s)
        # Since at matter-radiation equality rho_r = rho_m = rho_DM / (Omega_DM / Omega_m):
        # f_PBH = (Omega_m / Omega_DM) * (M_crit / M_0) * beta * ratio_a
        beta_for_f1 = (0.264 / 0.315) * (M0_val / Mc) / ratio_a
        # Required constraint from BBN/CMB/EGRB if M_0 > 1e9 g:
        # At M_0 = 5.1e14 g, EGRB (Fermi-LAT) requires f_PBH(M_0) < ~1e-9 (no-evap equivalent)
        # Which means f_PBH(relic from M_0=5.1e14 g) < (M_crit / M_0) * 1e-9!
        print(f"  m_chi={m_chi:.1e} GeV, M_crit={Mc:.2f} g | {M0_tag}:")
        print(f"    t_form = {t_form_s:.3e} s, beta(f_relic=1) = {beta_for_f1:.3e}")
        print(f"    Evap/Relic energy ratio (M_0/M_crit - 1) = {evap_to_relic:.3e}")
        print(f"    If f_relic=1: n_0={n_relic_0_cm3:.3e} cm^-3, n_local={n_relic_local_cm3:.3e} cm^-3, Earth flux={flux_km2_yr:.3e} km^-2 yr^-1")
        if M0_val >= 1e14:
            f_max_EGRB = (Mc / M0_val) * 1e-9
            print(f"    EGRB bound implies f_relic <= {f_max_EGRB:.3e} (TOTALLY ruled out as DM)")
        relic_rows.append({
            "m_chi_GeV": m_chi,
            "M_crit_g": Mc,
            "M0_tag": M0_tag,
            "M0_g": M0_val,
            "t_form_s": t_form_s,
            "beta_for_f_relic_1": beta_for_f1,
            "evap_to_relic_ratio": evap_to_relic,
            "n_local_cm3_if_f1": n_relic_local_cm3,
            "earth_flux_km2_yr_if_f1": flux_km2_yr,
        })

    # 3b. Maximum initial mass M_0 where relics can still be 100% of DM (f_relic = 1)
    # without violating BBN (t_evap <= 0.1 s):
    # Note: for M_0 < 1e9 g, PBHs evaporate before BBN (t_evap < 1 s).
    # For M_0 = M_crit (if formed directly at M_crit or just above it):
    #   M_0 ~ 15 g -> t_form ~ 3.7e-37 s!
    #   Wait: check the Hubble scale H_inf at inflation!
    #   For Starobinsky/FQG inflation, H_inf ~ 1.4e13 GeV -> horizon mass at end of inflation:
    #     M_H(end of inflation) = 4 pi M_Pl_red^2 / H_inf = M_Pl^2 / (2 H_inf)
    H_inf_GeV = 1.4e13
    M_H_inf_GeV = (M_Pl_GeV ** 2) / (2.0 * H_inf_GeV)
    M_H_inf_g = M_H_inf_GeV * GeV_to_g
    print(f"\n  Inflationary horizon mass check (H_inf ~ {H_inf_GeV:.1e} GeV):")
    print(f"    M_H(end of inflation) = {M_H_inf_g:.3f} g = {M_H_inf_GeV:.3e} GeV")
    print(f"    Compare M_crit(m_chi=1.7e13 GeV) = {M_crit_curvature_g(1.7e13):.3f} g")
    print(f"    Compare M_crit(m_chi=2.0e13 GeV) = {M_crit_curvature_g(2.0e13):.3f} g")
    print(f"    Compare M_crit(m_chi=6.0e13 GeV) = {M_crit_curvature_g(6.0e13):.3f} g")
    print(f"    NOTE: A PBH formed at the end of inflation has M_0 ~ M_H_inf ~ 9.5 g,")
    print(f"    which is ALREADY BELOW M_crit(C) for m_chi <= 1.7e13 GeV!")

    # 3c. What about beta_BBN bound for M_0 in [1e9, 1e13] g?
    # From Carr et al. (2021) / Keith et al. (2020), for 1e9 g < M_0 < 1e10 g, beta' < 1e-18 to 1e-24!
    # Therefore surviving relic abundance f_relic = (M_crit / M_0) * (beta'/1e-18) * (M_0/1e15)^(-1/2)
    # Check exact numbers:
    print("\n  Check BBN/CMB-allowed max f_relic from M_0 >= 1e9 g:")
    for M0_g, beta_max, bound_name in [
        (1.0e9,  1.0e-18, "BBN (n/p, D/H)"),
        (1.0e10, 1.0e-22, "BBN (4He, 3He/D)"),
        (1.0e11, 1.0e-24, "BBN + CMB mu-distortion"),
        (1.0e13, 1.0e-26, "CMB y-distortion/anisotropy"),
        (5.1e14, 1.0e-27, "EGRB (Fermi-LAT)"),
    ]:
        Mc = M_crit_curvature_g(1.7e13)
        t_form_s = M0_g / (gamma_coll * 2.019e38)
        ratio_a = (106.75 / 3.91) ** (1.0 / 3.0) * (3.36 / 106.75) ** 0.25 * math.sqrt(t_eq_sec / t_form_s)
        f_relic_max = (0.315 / 0.264) * (Mc / M0_g) * beta_max * ratio_a
        print(f"    M_0={M0_g:.1e} g ({bound_name}, beta'<={beta_max:.0e}): f_relic_max = {f_relic_max:.2e}")

    # 4. Final burst / acceleration scenario at T_H ~ m_chi
    print("\n--- TABLE 4: FINAL BURST / ACCELERATION SCENARIO AT T_H ~ m_chi ---")
    burst_rows = []
    for label, m_chi in [("m_chi=1e10", 1e10), ("m_chi=1e12", 1e12), ("W30-A10", 1.7e13), ("Inf-low", 2.0e13), ("Inf-high", 6.0e13), ("m_chi=1e15", 1e15), ("m_chi=1e16", 1e16)]:
        Mc = M_crit_curvature_g(m_chi)
        Mt = M_crit_T_direct_g(m_chi)
        E_total_Mc_GeV = Mc * g_to_GeV
        E_total_Mc_erg = E_total_Mc_GeV * GeV_to_J * 1e7
        E_total_Mt_GeV = Mt * g_to_GeV
        # Mean/peak Hawking energy of a photon at T_H = m_chi is <E> ~ 5.7 T_H (spin 1),
        # while E_cut for fakeon threshold is ~ m_chi (or m_chi / 2 at 2-body threshold).
        E_cut_GeV = m_chi
        E_cut_eV = E_cut_GeV * 1e9
        # Number of quanta of energy ~ m_chi emitted if total mass M_crit converts into E ~ m_chi:
        N_quanta_Mc = E_total_Mc_GeV / E_cut_GeV
        # Pair-production / photon-CMB mean free path note:
        # Above ~100 TeV (1e5 GeV), gamma-rays are attenuated on EBL/CMB (lambda_gg < 10 kpc at PeV-EeV!).
        # Above ~1e11 GeV (10^20 eV), even neutrinos face Earth absorption; UHECR / EeV photons cascade
        # on CMB/IRB into GeV-TeV secondary cascade photons.
        # Compare detector ceilings:
        #   CTA:        ~20 GeV - 300 TeV (3e5 GeV)
        #   LHAASO:     ~100 GeV - 10 PeV (1e7 GeV)
        #   IceCube-Gen2 (optical + radio): ~1 TeV - 10^11 GeV (1e20 eV)
        #   Ratio E_cut / detector ceiling:
        cta_ratio = E_cut_GeV / 3.0e5
        lhaaso_ratio = E_cut_GeV / 1.0e7
        icg2_ratio = E_cut_GeV / 1.0e11
        # Total number of primary quanta emitted in the burst for local PBH explosion at d = 1 pc:
        d_1pc_cm = 3.0857e18
        fluence_1pc_cm2 = N_quanta_Mc / (4.0 * math.pi * d_1pc_cm ** 2)
        print(f"  {label:10s} (m_chi={m_chi:.1e} GeV): M_crit(C)={Mc:.3e} g, E_tot={E_total_Mc_erg:.3e} erg, N_quanta(E~m_chi)={N_quanta_Mc:.3e}")
        print(f"             E_cut/CTA={cta_ratio:.2e}, E_cut/LHAASO={lhaaso_ratio:.2e}, E_cut/IC-Gen2={icg2_ratio:.2e}, Fluence(1pc)={fluence_1pc_cm2:.3e} cm^-2")
        burst_rows.append({
            "label": label,
            "m_chi_GeV": m_chi,
            "M_crit_C_g": Mc,
            "M_crit_T_direct_g": Mt,
            "E_total_Mc_GeV": E_total_Mc_GeV,
            "E_total_Mc_erg": E_total_Mc_erg,
            "E_cut_GeV": E_cut_GeV,
            "E_cut_eV": E_cut_eV,
            "N_quanta_at_E_cut": N_quanta_Mc,
            "E_cut_over_CTA_300TeV": cta_ratio,
            "E_cut_over_LHAASO_10PeV": lhaaso_ratio,
            "E_cut_over_ICGen2_100EeV": icg2_ratio,
            "fluence_at_1pc_cm2": fluence_1pc_cm2,
        })

    # 5. Summary comparison with secondary cascade photons & observability limit
    # In the final stages of an evaporating PBH at M_0 = 5.1e14 g today:
    # From M_crit(C) ~ 15 g down to 0, the remaining energy is:
    Mc_ref = M_crit_curvature_g(1.7e13)
    E_rem_ref_GeV = Mc_ref * g_to_GeV
    E_rem_ref_erg = E_rem_ref_GeV * GeV_to_J * 1e7
    E_rem_ref_frac = Mc_ref / M0_today_0
    # In the last 1 second of a standard PBH's life, how much mass remains?
    M_last_1s = M_init_for_lifetime_sec(1.0, 0.0)
    M_last_1000s = M_init_for_lifetime_sec(1000.0, 0.0)
    print("\n--- KEY COMPARISON: FINAL 1s / 1000s vs M_crit ---")
    print(f"  Standard PBH remaining mass at t_left = 1 s:    M = {M_last_1s:.3e} g (T_H = {T_H_GeV(M_last_1s):.3e} GeV)")
    print(f"  Standard PBH remaining mass at t_left = 1000 s: M = {M_last_1000s:.3e} g (T_H = {T_H_GeV(M_last_1000s):.3e} GeV)")
    print(f"  At M_crit(C) = {Mc_ref:.2f} g (m_chi = 1.7e13 GeV):")
    print(f"    t_left = {tau_evap_from_to_sec(Mc_ref, 0.0):.3e} s")
    print(f"    Total energy in burst = {E_rem_ref_erg:.3e} erg (fraction of M_0(today) = {E_rem_ref_frac:.3e})")
    print(f"    For comparison, energy released in last 1 s of standard PBH = {M_last_1s * g_to_GeV * GeV_to_J * 1e7:.3e} erg")
    print(f"    Fraction of last-1s burst energy affected by M_crit = {Mc_ref / M_last_1s:.3e}")

    # 6. Check Hawking spectrum at T_H = 100 TeV (CTA range) vs M_crit
    M_at_100TeV = M_g_from_T_H(1.0e5)
    print(f"  At T_H = 100 TeV (CTA ceiling): M = {M_at_100TeV:.3e} g, tau_left = {tau_evap_from_to_sec(M_at_100TeV, 0.0):.3e} s")
    print(f"    eta(r_s) at T_H = 100 TeV (for m_chi = 1.7e13 GeV) = {sqrt_C2_rs_GeV2(M_at_100TeV)/(1.7e13**2):.3e}")
    M_at_1PeV = M_g_from_T_H(1.0e6)
    print(f"  At T_H = 1 PeV (LHAASO range):  M = {M_at_1PeV:.3e} g, tau_left = {tau_evap_from_to_sec(M_at_1PeV, 0.0):.3e} s")
    print(f"    eta(r_s) at T_H = 1 PeV (for m_chi = 1.7e13 GeV)   = {sqrt_C2_rs_GeV2(M_at_1PeV)/(1.7e13**2):.3e}")

    # Save complete JSON summary
    summary = {
        "track": "Wave 31 Track A8",
        "date": "2026-12-22",
        "constants": {
            "M_Pl_GeV": M_Pl_GeV,
            "M_Pl_g": M_Pl_g,
            "M_Pl_red_GeV": M_Pl_red_GeV,
            "t_0_sec": t_0_sec,
            "C_Page_g3_per_s": C_Page_g3_per_s,
            "C_MW_g3_per_s": C_MW_g3_per_s,
        },
        "ratios": {
            "M_crit_C_over_M_crit_T_2pi": 4.0 * (0.75 ** 0.25),
            "M_crit_C_over_M_crit_T_direct": 8.0 * math.pi * (0.75 ** 0.25),
        },
        "standard_benchmarks": {
            "M0_BBN_1s_g": M0_BBN_0,
            "M0_eq_51kyr_g": M0_eq_0,
            "M0_CMB_380kyr_g": M0_CMB_0,
            "M0_today_13p8Gyr_g": M0_today_0,
            "M_last_1s_g": M_last_1s,
            "M_last_1000s_g": M_last_1000s,
            "M_at_TH_100TeV_g": M_at_100TeV,
            "M_at_TH_1PeV_g": M_at_1PeV,
            "M_H_end_of_inflation_g": M_H_inf_g,
        },
        "m_chi_scan": scan_rows,
        "evaporation_shifts": evap_rows,
        "relic_scenarios": relic_rows,
        "burst_scenarios": burst_rows,
    }
    with open(OUT_DIR / "pbh_fqg_w31_a8_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved outputs to {OUT_DIR}/pbh_fqg_w31_a8_summary.json and pbh_m_crit_scan.csv")

if __name__ == "__main__":
    main()
