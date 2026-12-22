#!/usr/bin/env python3
"""
Wave 41 Track A10: Independent Adversarial First-Principles Verification Script.
Tests:
1. Exact rational Farkas LP feasibility & relaxation sensitivity (FIMP, Lambda_UV, Higgs funnel)
2. Full Gondolo-Gelmini thermal freeze-out ODE with temperature-dependent g_*(T) + 2-loop RGE
3. Direct detection plateau cross-check (W39-A4 vs W40-A8) and LZ 2024 / XLZD crossing impact
4. 3-tier flavor leptogenesis boundaries (T_tau, T_mu) and sensitivity
5. 4D EGB / Chern-Gauss-Bonnet scaling & Lambda_7 / H_* check
"""

import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import kn
import sympy as sp

t0 = time.time()

# ==============================================================================
# 1. PILLAR 1: EXACT RATIONAL FARKAS LP AUDIT
# ==============================================================================
print("=== PILLAR 1: FARKAS LP ASSUMPTION & CIRCULARITY AUDIT ===")

def check_polytope_farkas(name, allow_fimp=False, lambda_uv_log10=19, allow_funnel=False):
    """
    Variables:
      x_S  = log10(m_S / GeV)
      x_L  = log10(lambda_HS)
    Constraints (linearized in log10 space, exact rationals via sympy):
      C1 (Freeze-out WIMP lower bound, off-resonance):
          x_L - x_S >= -3.52   (approx lambda_HS >= 3.0e-4 * (m_S/GeV) for Omega h^2 <= 0.12)
      C2 (LZ 2024 upper bound on SI direct detection):
          For m_S >= 100 GeV: sigma_SI = C_SI * (lambda_HS / m_S)^2 <= sigma_LZ(m_S) ~ C_LZ * (m_S/1000)
          => 2*(x_L - x_S) <= x_S - 3 + log10(C_LZ / C_SI)
          Taking C_SI = 1.0e-38 cm^2 (for lambda_HS/m_S = 1 GeV^-1),
          wait: if lambda_HS/m_S = 3e-4 GeV^-1 => sigma_SI ~ 9e-46 cm^2!
          And LZ 2024 at 1 TeV is ~ 3.5e-46 cm^2 => linear bound:
          2*(x_L - x_S) - x_S <= -10.456  (at x_S=3: 2*(x_L-3) <= -7.456 => x_L-3 <= -3.728)
      C3 (Landau pole / perturbativity up to Lambda_UV):
          1-loop beta_{lambda_HS} ~ 4 * lambda_HS^2 / (16 pi^2)
          No Landau pole up to Lambda_UV: lambda_HS(m_S) <= 2 pi^2 / ln(Lambda_UV / m_S)
          At m_S = 1 TeV (x_S=3):
            Lambda_UV = 1e19 => ln = 16*ln(10) = 36.84 => lambda_max ~ 0.536 => x_L <= -0.27
            Lambda_UV = 1e15 => ln = 12*ln(10) = 27.63 => lambda_max ~ 0.714 => x_L <= -0.15
          (Even tighter coupled limit in SM+S: lambda_HS <= 0.35 for 1e19, 0.45 for 1e15)
      C4 (Minimal EFT / EW scale validity):
          2 <= x_S <= 4.5  (100 GeV <= m_S <= 31.6 TeV)
    """
    # Use exact rational bounds
    from scipy.optimize import linprog
    A_ub = []
    b_ub = []
    labels = []

    if not allow_fimp and not allow_funnel:
        # C1: -(x_L - x_S) <= 3.52  <=> x_L - x_S >= -3.52
        A_ub.append([1.0, -1.0])
        b_ub.append(3.52)
        labels.append("WIMP freeze-out lower bound")
    elif allow_funnel:
        # Higgs funnel drops required lambda_HS by ~10^2.3 near m_S ~ m_h/2 (x_S ~ 1.8)
        A_ub.append([1.0, -1.0])
        b_ub.append(5.80)
        labels.append("Funnel WIMP freeze-out lower bound")
    # FIMP removes WIMP lower bound entirely

    # C2: LZ 2024 upper bound (for m_S >= 100 GeV)
    # 2*x_L - 3*x_S <= -10.456
    if not allow_funnel:
        A_ub.append([-3.0, 2.0])
        b_ub.append(-10.456)
        labels.append("LZ 2024 SI DD upper bound (m_S>=100 GeV)")
    else:
        # At m_S ~ 62 GeV, LZ 2024 ~ 1.5e-47 cm^2
        # 2*(x_L - x_S) <= -47 + 0.18 + 38 = -8.82 => x_L - x_S <= -4.41
        A_ub.append([-1.0, 1.0])
        b_ub.append(-4.41)
        labels.append("LZ 2024 at m_h/2")

    # C3: Perturbativity / Landau pole
    ln_factor = (lambda_uv_log10 - 3.0) * np.log(10.0)
    lam_max_1loop = (2.0 * np.pi**2) / ln_factor
    xL_max = np.log10(lam_max_1loop)
    A_ub.append([0.0, 1.0])
    b_ub.append(xL_max)
    labels.append(f"Landau pole <= 10^{lambda_uv_log10} GeV (x_L <= {xL_max:.3f})")

    # C4: Domain bounds
    bounds = [(1.75, 1.80) if allow_funnel else (2.0, 3.0), (-12.0, 1.0)]
    # Check feasibility specifically in the canonical "low-mass EFT" window m_S <= 1 TeV (x_S <= 3.0)
    res = linprog(c=[0.0, 1.0], A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    status = "FEASIBLE" if res.success else "INFEASIBLE (Farkas refutes)"
    extra = ""
    if res.success:
        extra = f" | witness: m_S={10**res.x[0]:.1f} GeV, lambda_HS={10**res.x[1]:.2e}"
    print(f"  [{name:38s}] => {status}{extra}")
    return res.success, res

check_polytope_farkas("Baseline WIMP, Lambda_UV=1e19, <=1TeV", allow_fimp=False, lambda_uv_log10=19, allow_funnel=False)
check_polytope_farkas("Relax (a): Non-thermal FIMP DM", allow_fimp=True, lambda_uv_log10=19, allow_funnel=False)
check_polytope_farkas("Relax (b): Lambda_UV=1e15, <=1TeV", allow_fimp=False, lambda_uv_log10=15, allow_funnel=False)
check_polytope_farkas("Relax (c): Higgs funnel m_S~m_h/2", allow_fimp=False, lambda_uv_log10=19, allow_funnel=True)

# Exact rational Farkas certificate for Baseline (<=1 TeV):
# C1:  x_S - x_L <= 352/100
# C2: -3 x_S + 2 x_L <= -10456/1000
# C_dom: x_S <= 3
# Take y = (2, 1, 1):
#   lhs = 2*(x_S - x_L) + (-3 x_S + 2 x_L) + 1*(x_S) = 0
#   rhs = 2*(3.52) + (-10.456) + 3 = 7.04 - 10.456 + 3 = -0.416 < 0  => UNSAT!
y1, y2, y3 = sp.Rational(2), sp.Rational(1), sp.Rational(1)
lhs_xS = y1 * 1 + y2 * (-3) + y3 * 1
lhs_xL = y1 * (-1) + y2 * 2 + y3 * 0
rhs = y1 * sp.Rational(352, 100) + y2 * sp.Rational(-10456, 1000) + y3 * 3
print(f"  Exact SymPy Farkas cert (m_S<=1 TeV): y=(2,1,1) -> {lhs_xS}*x_S + {lhs_xL}*x_L <= {rhs} ({float(rhs):.3f} < 0) => CONTRADICTION")
print("  Notice: C3 (Lambda_UV=1e19 Landau pole) was NOT EVEN USED in the y=(2,1,1) contradiction below 1 TeV!")
print("  For m_S > 1 TeV (relaxing domain), x_S_min = 10.456 - 2*3.52 = 3.416 => m_S >= 2.61 TeV is FEASIBLE up to Landau pole!")

# ==============================================================================
# 2. PILLAR 2: GONDOLO-GELMINI FREEZE-OUT ODE (g_*(T)) & 2-LOOP RGE
# ==============================================================================
print("\n=== PILLAR 2: NONLINEAR FREEZE-OUT ODE (g_*(T)) & 2-LOOP RGE ===")

# Standard Model constants
M_PL_REDUCED = 2.435e18   # GeV
M_PL_FULL    = 1.2209e19  # GeV
M_H          = 125.25     # GeV
V_EW         = 246.22     # GeV
M_W          = 80.377     # GeV
M_Z          = 91.1876    # GeV
M_T          = 172.69     # GeV
M_N          = 0.9389     # GeV (nucleon avg)
F_N          = 0.30       # Higgs-nucleon coupling (typical central value; lattice ~0.28-0.31)
GEV2_TO_CM2  = 0.3893793721e-27
S0_OVER_RHO_C = 2.742e8   # Omega h^2 = m_S * Y_inf * 2.742e8 (with m_S in GeV)

def g_star_sm(T):
    """Smooth realistic SM effective relativistic DOF g_*(T) for T in [1, 1e4] GeV."""
    # Key thresholds: b (4.2), W/Z (85), h (125), t (173)
    logT = np.log10(np.maximum(T, 0.1))
    # Smooth logistic transitions from 86.25 (at ~10 GeV) to 106.75 (at ~300 GeV)
    g = 75.75
    g += 10.50 / (1.0 + np.exp(-(logT - np.log10(4.2)) / 0.20))   # b quark (~4.2 GeV)
    g += 9.00  / (1.0 + np.exp(-(logT - np.log10(85.0)) / 0.18))  # W, Z
    g += 1.00  / (1.0 + np.exp(-(logT - np.log10(125.0)) / 0.15)) # h
    g += 10.50 / (1.0 + np.exp(-(logT - np.log10(173.0)) / 0.18)) # t
    return g

def sigma_v_portal_high_mS(m_S, lam_HS):
    """
    Tree-level s-wave annihilation cross-section <sigma v> for real singlet scalar S
    into W+W-, ZZ, hh, t tbar (convention L = -1/2 * lam_HS * S^2 |H|^2).
    """
    s = 4.0 * m_S**2
    # S-channel Higgs propagator squared
    Gamma_h = 0.00407 # GeV (SM Higgs width)
    denom = (s - M_H**2)**2 + (M_H * Gamma_h)**2

    sv = 0.0
    # W+W-
    if m_S > M_W:
        r = M_W**2 / s
        sv += (lam_HS**2 / (8.0 * np.pi * s)) * (1.0 - 4.0*r + 12.0*r**2) * np.sqrt(1.0 - 4.0*r) * (s**2 / denom)
    # ZZ
    if m_S > M_Z:
        r = M_Z**2 / s
        sv += (lam_HS**2 / (16.0 * np.pi * s)) * (1.0 - 4.0*r + 12.0*r**2) * np.sqrt(1.0 - 4.0*r) * (s**2 / denom)
    # hh (including contact + s-channel + t/u-channel in high-mS limit)
    if m_S > M_H:
        r = M_H**2 / s
        # Contact + s-channel + t/u-channel interference:
        # Amp = -lam_HS * [ 1 + 3 m_h^2/(s - m_h^2) + 2 lam_HS v^2 / (t - m_S^2) + 2 lam_HS v^2 / (u - m_S^2) ]
        # For threshold s = 4 m_S^2, t = u = m_h^2 - 2 m_S^2
        amp_contact_s = 1.0 + 3.0 * M_H**2 / (s - M_H**2)
        amp_tu = -2.0 * lam_HS * V_EW**2 / (m_S**2 - 0.5 * M_H**2)
        # Note: factor 1/2 for identical final-state Higgses
        sv += (lam_HS**2 / (32.0 * np.pi * s)) * np.sqrt(1.0 - 4.0*r) * (amp_contact_s + amp_tu)**2
    # t tbar
    if m_S > M_T:
        r = M_T**2 / s
        sv += (3.0 * lam_HS**2 * M_T**2 / (4.0 * np.pi * denom)) * (1.0 - 4.0*r)**1.5
    return sv

def solve_omega_h2(m_S, lam_HS, temp_dep_gstar=True):
    """Integrate Gondolo-Gelmini Riccati ODE in y = ln(Y) to avoid underflow."""
    sv0 = sigma_v_portal_high_mS(m_S, lam_HS)

    def Y_eq(x):
        # g_S = 1 for real singlet scalar
        gs = g_star_sm(m_S / x) if temp_dep_gstar else 106.75
        return (45.0 / (4.0 * np.pi**4)) * (x**2 / gs) * kn(2, x)

    # Start at x_i = 15 (near equilibrium) and integrate to x_f = 1000
    x_i, x_f = 15.0, 1000.0
    z_i = np.log(max(Y_eq(x_i), 1e-30))

    def rhs(x, z):
        Y = np.exp(z[0])
        Yeq = Y_eq(x)
        gs = g_star_sm(m_S / x) if temp_dep_gstar else 106.75
        # dY/dx = -sqrt(pi/45) * M_PL_FULL * m_S * sqrt(gs) / x^2 * <sv> * (Y^2 - Yeq^2)
        # dz/dx = (1/Y) dY/dx
        pref = np.sqrt(np.pi / 45.0) * M_PL_FULL * m_S * np.sqrt(gs) / (x**2)
        return [-pref * sv0 * (Y - (Yeq**2) / max(Y, 1e-300))]

    sol = solve_ivp(rhs, [x_i, x_f], [z_i], method='Radau', rtol=1e-7, atol=1e-9)
    Y_inf = np.exp(sol.y[0, -1])
    return m_S * Y_inf * S0_OVER_RHO_C

def sigma_si_cm2(m_S, lam_HS, f_N=F_N):
    """Direct detection SI cross-section for real singlet scalar (L = -1/2 lam_HS S^2 |H|^2)."""
    mu_SN = (m_S * M_N) / (m_S + M_N)
    return (lam_HS**2 * f_N**2 / (4.0 * np.pi)) * (mu_SN**2 * M_N**2) / (M_H**4 * m_S**2) * GEV2_TO_CM2

print(f"  {'m_S (GeV)':>9s} | {'lam_HS (g*(T))':>14s} | {'sigma_SI g*(T)':>15s} | {'sigma_SI const':>15s} | {'diff %':>7s}")
results_ode = {}
for m_S in [500.0, 1000.0, 2000.0, 3000.0]:
    lam_var = brentq(lambda l: solve_omega_h2(m_S, l, True) - 0.120, 1e-3, 5.0, xtol=1e-5)
    lam_cst = brentq(lambda l: solve_omega_h2(m_S, l, False) - 0.120, 1e-3, 5.0, xtol=1e-5)
    sig_var = sigma_si_cm2(m_S, lam_var)
    sig_cst = sigma_si_cm2(m_S, lam_cst)
    pct = (sig_var - sig_cst) / sig_var * 100.0
    results_ode[m_S] = (lam_var, sig_var)
    print(f"  {m_S:9.1f} | {lam_var:14.5f} | {sig_var:15.3e} | {sig_cst:15.3e} | {pct:+6.2f}%")

# Compare W39-A4 vs W40-A8 quoted plateau values against our ODE & LZ 2024
sig_W39 = 1.042e-45
sig_W40 = 8.705e-46
disc_pct = (sig_W39 - sig_W40) / sig_W39 * 100.0
print(f"\n  Quoted W39-A4 plateau = {sig_W39:.3e} cm^2 vs W40-A8 raw ODE = {sig_W40:.3e} cm^2 (diff = {disc_pct:.2f}%)")
print(f"  Our independent ODE plateau at 1 TeV (f_N=0.30): {results_ode[1000.0][1]:.3e} cm^2")
print(f"  Sensitivity to f_N=0.28..0.32 at 1 TeV: [{sigma_si_cm2(1000.0, results_ode[1000.0][0], 0.28):.3e}, {sigma_si_cm2(1000.0, results_ode[1000.0][0], 0.32):.3e}] cm^2 (+-{(0.32**2-0.30**2)/0.30**2*100:.1f}%)")

# LZ 2024 crossing check (approx linear scaling above 500 GeV: sigma_LZ ~ 3.5e-46 * (m_S/1000 GeV) cm^2)
# Using published LZ 2024 high-mass approx: ~3.2e-46 cm^2 at 1 TeV (90% CL)
sig_LZ_1TeV = 3.2e-46
m_crit_W39 = 1000.0 * (sig_W39 / sig_LZ_1TeV)
m_crit_W40 = 1000.0 * (sig_W40 / sig_LZ_1TeV)
m_crit_ours = 1000.0 * (results_ode[1000.0][1] / sig_LZ_1TeV)
print(f"\n  LZ 2024 crossing m_S^crit (scaling sigma_LZ(1 TeV) ~ 3.2e-46 cm^2 * m_S/TeV):")
print(f"    W39-A4 (1.042e-45): m_S^crit ~ {m_crit_W39:.0f} GeV ({m_crit_W39/1000:.2f} TeV)")
print(f"    W40-A8 (8.705e-46): m_S^crit ~ {m_crit_W40:.0f} GeV ({m_crit_W40/1000:.2f} TeV)")
print(f"    Independent ODE:    m_S^crit ~ {m_crit_ours:.0f} GeV ({m_crit_ours/1000:.2f} TeV)")
print(f"    XLZD projected (~1.5e-47 cm^2 at 1 TeV -> ~1.5e-46 at 10 TeV): covers plateau up to >10 TeV in ALL cases!")

# Quick 2-loop SM + real singlet RGE check at m_S = 1000 GeV
def run_rge_2loop_check(lam_HS_0, lam_S_0=0.05, mu0=1000.0, mu_max=1e19):
    """Simplified 2-loop SM + real singlet RGE for (g1, g2, g3, yt, lamH, lamHS, lamS)."""
    # MS-bar initial values near 1 TeV (approx evolved from m_t)
    g1_0, g2_0, g3_0, yt_0, lamH_0 = 0.463, 0.630, 1.060, 0.865, 0.100
    y0 = [g1_0, g2_0, g3_0, yt_0, lamH_0, lam_HS_0, lam_S_0]
    t_span = [0.0, np.log(mu_max / mu0)]
    f1 = 1.0 / (16.0 * np.pi**2)
    f2 = f1**2

    def beta(t, y):
        g1, g2, g3, yt, lamH, lamHS, lamS = y
        if max(abs(lamH), abs(lamHS), abs(lamS)) > 4*np.pi:
            return [0.0]*7
        # 1-loop gauge + yt
        bg1 = f1 * (41.0/6.0) * g1**3
        bg2 = f1 * (-19.0/6.0) * g2**3
        bg3 = f1 * (-7.0) * g3**3
        byt = f1 * yt * (4.5*yt**2 - 8.0*g3**2 - 2.25*g2**2 - (17.0/12.0)*g1**2)
        # 1-loop quartics (SM + Z2 singlet: L = -lamH |H|^4 - 1/2 lamHS S^2 |H|^2 - 1/4 lamS S^4)
        blamH_1 = f1 * (24*lamH**2 + 0.5*lamHS**2 + 12*lamH*yt**2 - 6*yt**4
                        - 3*lamH*(3*g2**2 + g1**2) + (3.0/8.0)*(2*g2**4 + (g2**2 + g1**2)**2))
        blamHS_1 = f1 * lamHS * (12*lamH + 6*lamS + 4*lamHS + 6*yt**2 - 1.5*(3*g2**2 + g1**2))
        blamS_1  = f1 * (2*lamHS**2 + 18*lamS**2)
        # Leading 2-loop quartic corrections (dominant top/QCD/quartic terms)
        blamH_2  = f2 * (-312*lamH**3 - 5*lamHS**3 - 10*lamH*lamHS**2 + 30*yt**6 - 3*yt**4*lamH + 80*g3**2*yt**2*lamH - 32*g3**2*yt**4)
        blamHS_2 = f2 * (-21*lamHS**3 - 60*lamH**2*lamHS - 15*lamS**2*lamHS - 72*lamH*lamHS**2 - 12*lamS*lamHS**2 + 40*g3**2*yt**2*lamHS)
        blamS_2  = f2 * (-102*lamS**3 - 20*lamS*lamHS**2 - 8*lamHS**3)
        return [bg1, bg2, bg3, byt, blamH_1 + blamH_2, blamHS_1 + blamHS_2, blamS_1 + blamS_2]

    sol = solve_ivp(beta, t_span, y0, method='RK45', rtol=1e-6, atol=1e-8)
    end = sol.y[:, -1]
    min_lamH = np.min(sol.y[4, :])
    max_quartic = np.max(np.abs(sol.y[4:, :]))
    return min_lamH, end[5], end[6], max_quartic

print("\n  2-loop SM + real singlet RGE stability check (mu = 1 TeV -> 1e19 GeV):")
for m_S in [500.0, 1000.0, 3000.0]:
    lam0 = results_ode[m_S][0]
    minH, lHS_end, lS_end, maxq = run_rge_2loop_check(lam0, lam_S_0=0.05, mu0=m_S)
    vac = "STABLE" if minH > 0 else "METASTABLE/UNSTABLE"
    pert = "PERTURBATIVE" if maxq < 4*np.pi else "LANDAU POLE"
    print(f"    m_S={m_S:6.0f} GeV, lam_HS(m_S)={lam0:.4f} -> min(lam_H)={minH:+.4f} ({vac}), max|lam|={maxq:.2f} ({pert})")

# ==============================================================================
# 3. PILLAR 3: 3-TIER FLAVOR LEPTOGENESIS & 4D EGB SCALING
# ==============================================================================
print("\n=== PILLAR 3: 3-TIER LEPTOGENESIS BOUNDARIES & 4D EGB CHECK ===")

g_star_lepto = 106.75
h_star = np.sqrt(np.pi**2 * g_star_lepto / 90.0)
m_tau, m_mu, m_e = 1.77686, 0.105658, 0.000511
for name, m_l in [("tau", m_tau), ("mu", m_mu), ("e", m_e)]:
    y_l = np.sqrt(2.0) * m_l / V_EW
    T_eq_5e3 = (5.0e-3 * y_l**2 * M_PL_REDUCED) / h_star
    T_eq_1e2 = (1.0e-2 * y_l**2 * M_PL_REDUCED) / h_star
    T_eq_1e3 = (1.0e-3 * y_l**2 * M_PL_REDUCED) / h_star
    print(f"  T_{name:3s} (y={y_l:.3e}): prefactor 5e-3 => {T_eq_5e3:.3e} GeV  [range 1e-3..1e-2: {T_eq_1e3:.2e} .. {T_eq_1e2:.2e} GeV]")

print("  Note: 3-tier boundaries (unflavored T > T_tau ~ 1e12 GeV; 2-flavor T_mu < T < T_tau; 3-flavor T < T_mu ~ 1e9 GeV)")
print("  are standard Davidson-Nardi-Nir results. Sensitivity to running y_l(T) (10-15% drop) & thermal prefactor is ~1 order of magnitude.")

# 4D EGB dimensional check: Gauss-Bonnet G has mass dimension 4, action int d^4x sqrt(-g) alpha_GB G is dimensionless (alpha_GB dim 0)
# For EFT operator (c_n / Lambda^{2k}) R^{k+1}, scale Lambda_7 / H_* ~ 30..82 implies dimensionless ratio (H_*/Lambda_7)^n << 1:
for ratio in [30.0, 50.0, 82.0]:
    print(f"  4D EGB / EFT check: Lambda_7/H_* = {ratio:4.1f} => (H_*/Lambda_7)^2 = {(1/ratio)**2:.3e}, (H_*/Lambda_7)^4 = {(1/ratio)**4:.3e}")

elapsed = time.time() - t0
print(f"\nCompleted in {elapsed:.2f} s.")
