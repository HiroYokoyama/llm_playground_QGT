import time
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

t0 = time.time()

print("=" * 72)
print("WAVE 42 TRACK A10 — ADVERSARIAL FIRST-PRINCIPLES REFEREE VERIFICATION")
print("=" * 72)

# ==============================================================================
# PART 1: INTERVAL-ROBUST FARKAS STRESS TEST (SymPy exact rational arithmetic)
# ==============================================================================
print("\n[1] INTERVAL-ROBUST FARKAS STRESS TEST (SymPy)")
print("-" * 72)

# Physical constants
GeV_minus2_to_cm2 = 0.3893793721e-27
c_cm_s = 2.99792458e10
m_N = 0.9389187  # average nucleon mass [GeV]
m_h = 125.20     # Higgs mass [GeV] (PDG 2024)
v_246 = 246.21965
v_174 = v_246 / np.sqrt(2.0)

# Thermal relic benchmark (standard cosmology, w_reh = 1/3)
# High-mass singlet DM (L = -1/2 * lam_HS * S^2 * |H|^2):
# <sigma v> = lam_HS^2 / (16 * pi * m_S^2) [4 real scalar d.o.f. of H]
sigmav_rel_cm3s = 2.2e-26
sigmav_rel_GeV2 = sigmav_rel_cm3s / (GeV_minus2_to_cm2 * c_cm_s)
c_rel = np.sqrt(16.0 * np.pi * sigmav_rel_GeV2)  # lam_HS / m_S [GeV^-1]

def sigma_SI_cm2(lam_HS, m_S, f_N):
    mu_N = m_N * m_S / (m_N + m_S)
    sig_GeV2 = (lam_HS**2 * f_N**2 * mu_N**2 * m_N**2) / (4.0 * np.pi * m_h**4 * m_S**2)
    return sig_GeV2 * GeV_minus2_to_cm2

def plateau_cm2(f_N, c_r=c_rel):
    # m_S >> m_N => mu_N -> m_N
    sig_GeV2 = (c_r**2 * f_N**2 * m_N**4) / (4.0 * np.pi * m_h**4)
    return sig_GeV2 * GeV_minus2_to_cm2

print(f"Thermal c_rel = lam_HS/m_S = {c_rel:.6e} GeV^-1 (for <sig v> = {sigmav_rel_cm3s:.2e} cm^3/s)")
print(f"Plateau (f_N=0.308): {plateau_cm2(0.308):.4e} cm^2")
print(f"Plateau (f_N=0.300): {plateau_cm2(0.300):.4e} cm^2")
print(f"Plateau (f_N=0.280): {plateau_cm2(0.280):.4e} cm^2")
# Back-solve f_N that gives exactly 8.9468e-46 cm^2 at <sig v> = 2.2e-26
fN_check = np.sqrt(8.9468e-46 / plateau_cm2(1.0))
print(f"f_N yielding 8.9468e-46 cm^2 (at <sv>=2.2e-26): {fN_check:.4f}")
print(f"Scaling 8.9468e-46 * (0.28/0.308)^2 = {8.9468e-46 * (0.28/0.308)**2:.4e} cm^2")

# Also check what <sv> gives 8.9468e-46 at f_N=0.308 vs 0.300
sv_at_308 = sigmav_rel_cm3s * (8.9468e-46 / plateau_cm2(0.308))
sv_at_300 = sigmav_rel_cm3s * (8.9468e-46 / plateau_cm2(0.300))
print(f"Implied <sig v> for plateau=8.9468e-46: f_N=0.308 -> {sv_at_308:.3e}, f_N=0.300 -> {sv_at_300:.3e} cm^3/s")

# Symbolic Farkas lemma verifier for a linear system A*x <= b with x = (u, v) = (ln lam_HS, ln m_S)
def check_farkas_exact(name, A_rows, b_vals, y_vec):
    A = sp.Matrix(A_rows)
    b = sp.Matrix(b_vals)
    y = sp.Matrix(y_vec)
    nonneg = all(yi >= 0 for yi in y)
    zero_check = (y.T * A) == sp.zeros(1, A.cols)
    strict_neg = (y.T * b)[0]
    infeasible = nonneg and zero_check and (strict_neg < 0)
    print(f"  [{name}] y>=0:{nonneg}, y^T A == 0:{zero_check}, y^T b = {float(strict_neg):+.6f} -> FARKAS INFEASIBLE: {infeasible}")
    return infeasible, float(strict_neg)

# Core E1 (Off-funnel thermal WIMP + SM EW vacuum stabilization + DD LZ 2024):
# Constraints in (u, v) = (ln lam_HS, ln m_S):
#   (1) Relic density upper/exact (or lower bound for non-overclosure in radiation/stiff reh):
#       lam_HS / m_S >= c_rel * F_reh  =>  -u + v <= -ln(c_rel * F_reh)
#       (where F_reh = 1 for standard RD; F_reh > 1 for w_reh = 1 stiff reheating / kination!)
#   (2) Direct detection (LZ 2024 high-mass linear envelope: sig_SI <= sig_LZ_ref * (m_S / m_ref)):
#       lam_HS^2 / m_S^3 <= C_DD(f_N)  =>  2u - 3v <= ln(C_DD(f_N))
#   (3) 2-loop Landau-pole wall:
#       lam_HS <= lam_max              =>  u <= ln(lam_max)
# Notice that for the linear combination y = [3, 1, 1] on (1),(2),(3):
#   y^T A = 3*(-1, 1) + 1*(2, -3) + 1*(1, 0) = (0, 0) !!
# And y^T b = -3*ln(c_rel * F_reh) + ln(C_DD(f_N)) + ln(lam_max)
#           = ln( C_DD(f_N) * lam_max / (c_rel * F_reh)^3 )!
# Wait: that eliminates m_S AND lam_HS simultaneously! It gives an exact analytic certificate!

# LZ 2024 approximate bound at m_S = 1 TeV: sig_SI^LZ(1 TeV) ~ 6.0e-47 cm^2 (check linear scaling above 100 GeV)
# Using sig_SI = c_rel^2 * plateau_norm * ... -> at m_S_crit where LZ crosses 8.9468e-46:
# If LZ(1 TeV) = 5.6e-47 cm^2, then m_S_crit = 1 TeV * (8.9468e-46 / 5.6e-47) = 15.98 TeV!
sig_LZ_1TeV = 5.6e-47  # cm^2 at 1 TeV (matches m_S_crit ~ 16 TeV for 8.95e-46 plateau)
# Note: C_DD(f_N) = sig_LZ_1TeV * 4*pi*m_h^4 / (f_N^2 * m_N^4 * GeV_minus2_to_cm2 * 1000.0)
def ln_C_DD(f_N):
    return np.log(sig_LZ_1TeV * 4.0 * np.pi * m_h**4 / (f_N**2 * m_N**4 * GeV_minus2_to_cm2 * 1000.0))

print("\nCore E2 (Relic + LZ 2024 DD + 2-loop Landau pole wall lam_HS <= 0.63):")
A_E2 = [[-1, 1], [2, -3], [1, 0]]
y_E2 = [3, 1, 1]
lam_max_2L = 0.63

for label, fN, Freh in [
    ("Baseline (f_N=0.308, w=1/3)", 0.308, 1.0),
    ("Worst-case f_N=0.28, w=1/3", 0.280, 1.0),
    ("Worst-case f_N=0.28, w_reh=1 (F_reh=2.0)", 0.280, 2.0),
    ("Worst-case f_N=0.28, w_reh=1 (F_reh=10.0)", 0.280, 10.0),
]:
    b_E2 = [
        sp.Rational(-round(np.log(c_rel * Freh) * 10**6), 10**6),
        sp.Rational(round(ln_C_DD(fN) * 10**6), 10**6),
        sp.Rational(round(np.log(lam_max_2L) * 10**6), 10**6),
    ]
    check_farkas_exact(label, A_E2, b_E2, y_E2)

# Core E1 (Relic + LZ 2024 DD + EW vacuum stabilization lower bound lam_HS >= lam_stab(m_t)):
# Here (3') is: lam_HS >= lam_stab  => -u <= -ln(lam_stab)
# With (1) relic upper/exact bound (we can use the *overclosure* bound -u + v <= -ln(c_rel * Freh)
# OR exact relic u - v <= ln(c_rel * Freh)):
# To eliminate (u, v) using (1b) u - v <= ln(c_rel * Freh), (2) 2u - 3v <= ln(C_DD), (3') -u <= -ln(lam_stab):
# We need y1*(1,-1) + y2*(2,-3) + y3*(-1,0) = (0,0) => y2 = -y1/3 (not nonneg!).
# Instead, using (1a) -u + v <= -ln(c_rel * Freh) and (2) 2u - 3v <= ln(C_DD):
#   3*(1a) + 1*(2) gives -u <= -3*ln(c_rel * Freh) + ln(C_DD)  => u >= 3*ln(c_rel * Freh) - ln(C_DD)
#   That's a LOWER bound on lam_HS (the high-mass intersection lam_HS >= c_rel*m_S_crit ~ 4.9)!
#   So it conflicts with lam_HS <= lam_max (Core E2), NOT directly with lam_HS >= lam_stab!
# Check the *low-mass* off-funnel window (m_S in [m_h/2, ~1 TeV]) where sig_SI^LZ ~ const (flat near 50-100 GeV):
# At m_S ~ 100 GeV, LZ 2024 bound is ~ 1.0e-47 cm^2.
print("\nCore E1 (Relic + LZ 2024 DD + EW stabilization lam_HS >= lam_stab(m_t)):")
print("  NOTE: At m_t = 172.28 GeV (-1 sigma), SM vacuum is MORE stable -> lam_stab drops!")
print("  In the high-mass window (m_S > 1 TeV), LZ 2024 + relic density sets a LOWER bound on lam_HS (~4.9).")
print("  That is reinforced by lam_HS >= lam_stab, NOT contradicted by it!")
print("  The contradiction in E1 is only when paired with a *perturbativity/Landau* ceiling lam_HS <= 0.63 (i.e., Core E2).")
print("  At m_S in [65, 500] GeV, stabilization requirement lam_HS >= lam_stab(m_t) directly clashes with DD:")
for mt_lbl, lam_stab in [("m_t=172.57 (central)", 0.30), ("m_t=172.28 (-1 sigma)", 0.20), ("m_t=171.99 (-2 sigma)", 0.08)]:
    sig_at_100 = sigma_SI_cm2(lam_stab, 100.0, 0.28)
    print(f"    {mt_lbl}: lam_stab~{lam_stab:.2f} -> sigma_SI(m_S=100 GeV, f_N=0.28) = {sig_at_100:.2e} cm^2 (vs LZ ~1.0e-47 cm^2)")

# ==============================================================================
# PART 2: HIGGS-FUNNEL & HIGH-MASS PINCER INDEPENDENT CHECK
# ==============================================================================
print("\n[2] HIGGS-FUNNEL & HIGH-MASS PINCER INDEPENDENT CHECK")
print("-" * 72)

Gamma_h_SM = 4.07e-3  # GeV (SM Higgs total width at m_h = 125.2 GeV)

def lam_HS_from_BR(BR_max, m_S):
    arg = 1.0 - 4.0 * m_S**2 / m_h**2
    if arg <= 0.0:
        return np.inf
    Gamma_inv = Gamma_h_SM * BR_max / (1.0 - BR_max)
    lam2 = Gamma_inv * 32.0 * np.pi * m_h / (v_246**2 * np.sqrt(arg))
    return np.sqrt(lam2)

# Approximate LZ 2024 90% CL upper bound in [55, 65] GeV (~1.5e-47 cm^2 near 60 GeV)
sig_LZ_60 = 1.5e-47  # cm^2 (approximate LZ 2024 minimum region is ~0.9-1.5e-47 cm^2)

print("Higgs-funnel window m_S in [58.9, 62.6] GeV (m_h = 125.20 GeV, m_h/2 = 62.60 GeV):")
print(f"{'m_S [GeV]':>10} {'beta':>8} {'lam(BR<0.107)':>14} {'lam(BR<0.025)':>14} {'lam(LZ f=.308)':>15} {'lam(LZ f=.28)':>14}")
for mS in [58.9, 60.0, 61.0, 62.0, 62.4, 62.55, 62.59]:
    beta = np.sqrt(max(0.0, 1.0 - 4.0 * mS**2 / m_h**2))
    l_lhc = lam_HS_from_BR(0.107, mS)
    l_hl = lam_HS_from_BR(0.025, mS)
    mu_N = m_N * mS / (m_N + mS)
    l_lz_308 = np.sqrt(sig_LZ_60 / GeV_minus2_to_cm2 * 4.0 * np.pi * m_h**4 * mS**2 / (0.308**2 * mu_N**2 * m_N**2))
    l_lz_280 = np.sqrt(sig_LZ_60 / GeV_minus2_to_cm2 * 4.0 * np.pi * m_h**4 * mS**2 / (0.280**2 * mu_N**2 * m_N**2))
    print(f"{mS:10.2f} {beta:8.4f} {l_lhc:14.4f} {l_hl:14.4f} {l_lz_308:15.4f} {l_lz_280:14.4f}")

print("\nNOTE on Higgs funnel:")
print("  Inside m_S in [58.9, 62.6] GeV, thermal relic density only needs lam_HS ~ 1e-4 to 1e-2 (on resonance).")
print("  Both LHC BR(h->SS)<0.107 and HL-LHC BR<0.025 are FAR weaker than LZ 2024 in [58.9, 62.55] GeV!")
print("  HL-LHC only beats LZ if m_S is significantly lighter than ~55 GeV (away from funnel) — wait,")
print("  for m_S < 50 GeV, LZ 2024 weakens rapidly below ~30 GeV, while BR(h->SS) stays tight.")

print("\nHigh-mass pincer (T7 plateau vs 2-loop Landau-pole wall lam_HS^max = 0.63):")
for label, fN, plat in [("T7 baseline (f_N=0.308)", 0.308, 8.9468e-46), ("T7 worst-case (f_N=0.28)", 0.280, 7.394e-46)]:
    # Check across m_S_crit in [13, 17] TeV
    mS_crit_est = 1000.0 * (plat / sig_LZ_1TeV)
    lam_at_crit = c_rel * mS_crit_est
    margin = lam_at_crit / 0.63
    print(f"  {label}: plateau={plat:.4e} cm^2, m_S_crit={mS_crit_est/1e3:.2f} TeV (at LZ_1TeV={sig_LZ_1TeV:.1e}), lam_req={lam_at_crit:.2f}, margin={margin:.2f}x (>5x: {margin>5})")
    for mS_TeV in [13.0, 15.0, 16.0, 17.0]:
        lr = c_rel * (mS_TeV * 1000.0)
        print(f"    at m_S={mS_TeV:4.1f} TeV -> lam_HS_req={lr:.2f}, ratio lam_req/0.63 = {lr/0.63:.2f}x")

# ==============================================================================
# PART 3: T9 STRICT vs METASTABLE M_R^{max} INDEPENDENT 2-LOOP RGE CHECK
# ==============================================================================
print("\n[3] T9 STRICT vs METASTABLE M_R^{max} (2-LOOP SM+SINGLET+SEESAW RGE)")
print("-" * 72)

# Standard MS-bar inputs at mu = m_t = 172.57 GeV (Buttazzo et al. 2013 / PDG 2024)
# Using g1 = sqrt(5/3) * g' (GUT-normalized)
m_t_pole = 172.57
g1_0 = 0.461425   # sqrt(5/3)*g'(m_t)
g2_0 = 0.64779
g3_0 = 1.1666
yt_0 = 0.93558    # Buttazzo et al. central MS-bar y_t(m_t) for m_t=172.57-173.1 (will check exact sensitivity)
lamH_0 = 0.12604  # SM Higgs quartic (lambda_H |H|^4 convention!)

# Check normalization of SM Higgs potential:
# V(H) = -mu^2 |H|^2 + lam_H |H|^4  => m_h^2 = 2 * lam_H * v^2  => lam_H ~ 0.129 (tree), 0.12604 (MS-bar at m_t)
# Portal term: V_portal = (1/2) lam_Hphi * phi^2 * |H|^2 (real scalar phi)
#   => Delta beta_lamH^(1) = (1 / 16pi^2) * (1/2) * lam_Hphi^2
#   (If V_portal = lam_Hphi * |phi|^2 * |H|^2 for complex scalar, coeff is 1 instead of 1/2!)
# Seesaw Yukawa: L = -y_nu * Lbar * Htilde * N_R + (1/2) M_R N_R^c N_R
#   => m_nu = y_nu^2 * v_246^2 / (2 * M_R) = y_nu^2 * v_174^2 / M_R
#   => y_nu^2 = 2 * m_nu * M_R / v_246^2 = m_nu * M_R / v_174^2

m_nu_atm = 0.05e-9  # 0.05 eV in GeV (normal hierarchy dominant mass)
M_P_full = 1.2209e19
M_P_red = 2.435e18

def run_2loop_rge(M_R, lam_Hp0, y_nu_factor=1.0, portal_real=True, m_t_shift=0.0, mu_end=M_P_red, lam_S0=0.1):
    """
    2-loop SM + real/complex singlet + Type-I Seesaw (1 dominant N_R at mu >= M_R).
    State y = [g1, g2, g3, yt, lamH, lamHp, lamS, ynu]
    """
    t_start = np.log(m_t_pole)
    t_MR = np.log(M_R)
    t_end = np.log(mu_end)
    
    # Linear shift in yt_0 for m_t variation (d(yt)/d(m_t) ~ 0.0058 / GeV)
    yt_init = yt_0 + 0.0058 * m_t_shift
    
    # Estimate y_nu(M_R) = sqrt(y_nu_factor * 2 * m_nu * M_R / v_246^2)
    # Note: y_nu_factor=1.0 is CORRECT (2*m_nu*M_R/v_246^2 == m_nu*M_R/v_174^2)
    #       y_nu_factor=2.0 reproduces the BUG of using v_174 WITH the factor of 2!
    #       y_nu_factor=0.5 reproduces missing the factor of 2 with v_246!
    ynu_MR = np.sqrt(y_nu_factor * 2.0 * m_nu_atm * M_R / v_246**2)
    
    p_fac = 0.5 if portal_real else 1.0  # 1/2 for real scalar S, 1 for complex scalar
    
    def betas(t, y, seesaw_on):
        g1, g2, g3, yt, lamH, lamHp, lamS, ynu = y
        if not seesaw_on:
            ynu = 0.0
        
        g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
        yt_2, yt_4 = yt*yt, yt**4
        ynu_2, ynu_4 = ynu*ynu, ynu**4
        lamH_2, lamHp_2, lamS_2 = lamH*lamH, lamHp*lamHp, lamS*lamS
        
        k1 = 1.0 / (16.0 * np.pi**2)
        k2 = k1 * k1
        
        # 1-loop gauge (GUT-normalized g1 = sqrt(5/3) g')
        bg1_1 = (41.0/10.0) * g1**3
        bg2_1 = (-19.0/6.0) * g2**3
        bg3_1 = -7.0 * g3**3
        
        # 2-loop gauge
        bg1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2 - (3.0/10.0)*ynu_2)
        bg2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - (3.0/2.0)*yt_2 - (1.0/2.0)*ynu_2)
        bg3_2 = g3**3 * ((11.0/10.0)*g1_2 + (9.0/2.0)*g2_2 - 26.0*g3_2 - 2.0*yt_2)
        
        # 1-loop & 2-loop top Yukawa
        byt_1 = yt * ((9.0/2.0)*yt_2 + ynu_2 - (17.0/20.0)*g1_2 - (9.0/4.0)*g2_2 - 8.0*g3_2)
        byt_2 = yt * (
            -12.0*yt_4 - (9.0/4.0)*yt_2*ynu_2 - (9.0/4.0)*ynu_4
            + 6.0*lamH_2 - 12.0*lamH*yt_2 + (1.0/2.0)*p_fac*lamHp_2
            + yt_2 * ((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2)
            + ynu_2 * ((3.0/8.0)*g1_2 + (15.0/8.0)*g2_2)
            + (1187.0/600.0)*g1_2**2 - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
            - (23.0/4.0)*g2_2**2 + 9.0*g2_2*g3_2 - 108.0*g3_2**2
        )
        
        # 1-loop & 2-loop Higgs quartic (lambda_H |H|^4 convention!)
        blamH_1 = (
            24.0*lamH_2 - 6.0*yt_4 - 2.0*ynu_4 + 12.0*lamH*yt_2 + 4.0*lamH*ynu_2
            - 9.0*lamH*g2_2 - (9.0/5.0)*lamH*g1_2
            + (9.0/8.0)*g2_2**2 + (9.0/20.0)*g1_2*g2_2 + (27.0/200.0)*g1_2**2
            + p_fac * lamHp_2
        )
        blamH_2 = (
            -312.0*lamH**3 - 144.0*lamH_2*yt_2 - 48.0*lamH_2*ynu_2
            + 36.0*lamH_2*(3.0*g2_2 + (3.0/5.0)*g1_2)
            - 3.0*lamH*(yt_4 + (1.0/3.0)*ynu_4)
            + lamH*yt_2*((17.0/2.0)*g1_2 + (45.0/2.0)*g2_2 + 80.0*g3_2)
            + lamH*ynu_2*((3.0/2.0)*g1_2 + (15.0/2.0)*g2_2)
            + lamH*((1887.0/200.0)*g1_2**2 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_2**2)
            + 30.0*yt_4*yt_2 + 10.0*ynu_4*ynu_2
            - 32.0*yt_4*g3_2 - (8.0/5.0)*yt_4*g1_2
            - (9.0/4.0)*yt_2*g2_2**2 + (21.0/10.0)*yt_2*g1_2*g2_2 - (19.0/100.0)*yt_2*g1_2**2
            - (3.0/4.0)*ynu_2*g2_2**2 - (3.0/10.0)*ynu_2*g1_2*g2_2 - (3.0/100.0)*ynu_2*g1_2**2
            + (305.0/16.0)*g2_2**3 - (289.0/80.0)*g1_2*g2_2**2 - (559.0/400.0)*g1_2**2*g2_2 - (3411.0/2000.0)*g1_2**3
            # Singlet portal 2-loop contributions to lamH
            - p_fac * (10.0*lamH*lamHp_2 + 4.0*lamHp**3)
        )
        
        # 1-loop & 2-loop portal & singlet (sufficient precision for lam_Hp ~ 0 - 0.63)
        blamHp_1 = lamHp * (12.0*lamH + 6.0*lamS + 4.0*lamHp + 6.0*yt_2 + 2.0*ynu_2 - (9.0/10.0)*g1_2 - (9.0/2.0)*g2_2)
        blamHp_2 = lamHp * (
            -60.0*lamH_2 - 15.0*lamS_2 - (21.0/2.0)*lamHp_2 - 72.0*lamH*lamHp - 36.0*lamS*lamHp
            - (27.0/2.0)*yt_4 - (9.0/2.0)*ynu_4
            + (17.0/4.0)*g1_2*yt_2 + (45.0/4.0)*g2_2*yt_2 + 40.0*g3_2*yt_2
            + (3.0/4.0)*g1_2*ynu_2 + (15.0/4.0)*g2_2*ynu_2
            + (557.0/400.0)*g1_2**2 + (9.0/16.0)*g1_2*g2_2 - (145.0/16.0)*g2_2**2
        )
        blamS_1 = 18.0*lamS_2 + 2.0*lamHp_2
        blamS_2 = -306.0*lamS**3 - 20.0*lamS*lamHp_2 - 8.0*lamHp**3 + lamHp_2*(12.0*g2_2 + (12.0/5.0)*g1_2 - 12.0*yt_2 - 4.0*ynu_2)
        
        # 1-loop & 2-loop neutrino Yukawa
        bynu_1 = ynu * ((5.0/2.0)*ynu_2 + 3.0*yt_2 - (9.0/20.0)*g1_2 - (9.0/4.0)*g2_2) if seesaw_on else 0.0
        bynu_2 = ynu * (
            -3.0*ynu_4 - (27.0/4.0)*yt_4 - (27.0/4.0)*yt_2*ynu_2 + 6.0*lamH_2 - 12.0*lamH*ynu_2
            + ynu_2*((93.0/80.0)*g1_2 + (135.0/16.0)*g2_2)
            + yt_2*((17.0/8.0)*g1_2 + (45.0/8.0)*g2_2 + 20.0*g3_2)
            + (21.0/200.0)*g1_2**2 - (27.0/20.0)*g1_2*g2_2 - (23.0/4.0)*g2_2**2
        ) if seesaw_on else 0.0
        
        return [
            k1*bg1_1 + k2*bg1_2,
            k1*bg2_1 + k2*bg2_2,
            k1*bg3_1 + k2*bg3_2,
            k1*byt_1 + k2*byt_2,
            k1*blamH_1 + k2*blamH_2,
            k1*blamHp_1 + k2*blamHp_2,
            k1*blamS_1 + k2*blamS_2,
            k1*bynu_1 + k2*bynu_2,
        ]
    
    y0 = [g1_0, g2_0, g3_0, yt_init, lamH_0, lam_Hp0, lam_S0, 0.0]
    
    # Stage 1: m_t -> M_R
    sol1 = solve_ivp(lambda t, y: betas(t, y, False), (t_start, t_MR), y0, method='RK45', rtol=1e-7, atol=1e-9, max_step=0.5)
    y_MR = sol1.y[:, -1].copy()
    y_MR[7] = ynu_MR
    
    # Stage 2: M_R -> M_P
    sol2 = solve_ivp(lambda t, y: betas(t, y, True), (t_MR, t_end), y_MR, method='RK45', rtol=1e-7, atol=1e-9, max_step=0.5)
    
    lamH_all = np.concatenate([sol1.y[4], sol2.y[4]])
    lamHp_max = np.max(np.concatenate([sol1.y[5], sol2.y[5]]))
    return sol2.y[4, -1], np.min(lamH_all), ynu_MR, lamHp_max

def find_MR_max(lam_Hp0, target_lamH, y_nu_factor=1.0, portal_real=True, m_t_shift=0.0, mu_end=M_P_red):
    # Check if already below target at M_R = 1e11
    l_low, min_low, _, _ = run_2loop_rge(1e11, lam_Hp0, y_nu_factor, portal_real, m_t_shift, mu_end)
    if min_low < target_lamH:
        return 0.0, min_low
    l_high, min_high, _, _ = run_2loop_rge(1e16, lam_Hp0, y_nu_factor, portal_real, m_t_shift, mu_end)
    if min_high >= target_lamH:
        return np.inf, min_high
    lo, hi = 11.0, 16.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        _, mval, _, _ = run_2loop_rge(10**mid, lam_Hp0, y_nu_factor, portal_real, m_t_shift, mu_end)
        if mval >= target_lamH:
            lo = mid
        else:
            hi = mid
    return 10**(0.5*(lo+hi)), target_lamH

print("Baseline pure SM (lam_Hp=0, no seesaw):")
for mt_s in [0.0, -0.29, +0.29]:
    l_end, l_min, _, _ = run_2loop_rge(1e10, 0.0, y_nu_factor=0.0, m_t_shift=mt_s, mu_end=M_P_red)
    print(f"  m_t = {m_t_pole+mt_s:.2f} GeV: lam_H(M_P_red) = {l_end:+.5f}, min(lam_H) = {l_min:+.5f}")

print("\nTesting T9 M_R^{max} across criteria & normalizations (m_nu = 0.05 eV, M_P = 2.435e18 GeV):")
for label, lamHp, portal_real, target, ynuf in [
    ("lam_Hp=0.00, min>=0 (strict),    y_nu correct",       0.00, True,  0.0,     1.0),
    ("lam_Hp=0.00, min>=-0.0658,       y_nu correct",       0.00, True, -0.0658,  1.0),
    ("lam_Hp=0.59, min>=0 (strict),    y_nu correct (real)",0.59, True,  0.0,     1.0),
    ("lam_Hp=0.59, min>=-0.0658,       y_nu correct (real)",0.59, True, -0.0658,  1.0),
    ("lam_Hp=0.59, min>=0 (strict),    y_nu*sqrt(2) BUG",   0.59, True,  0.0,     2.0),
    ("lam_Hp=0.59, min>=-0.0658,       y_nu*sqrt(2) BUG",   0.59, True, -0.0658,  2.0),
    ("lam_Hp=0.59, min>=0 (strict),    y_nu/sqrt(2) BUG",   0.59, True,  0.0,     0.5),
    ("lam_Hp=0.59, min>=-0.0658,       y_nu/sqrt(2) BUG",   0.59, True, -0.0658,  0.5),
    ("lam_Hp=0.59, min>=0 (strict),    complex portal",     0.59, False, 0.0,     1.0),
    ("lam_Hp=0.59, min>=-0.0658,       complex portal",     0.59, False,-0.0658,  1.0),
]:
    mr, mv = find_MR_max(lamHp, target, y_nu_factor=ynuf, portal_real=portal_real)
    mr_str = f"{mr:.2e} GeV" if 0 < mr < 1e18 else ("EXCLUDED (<1e11)" if mr == 0 else ">1e16 GeV")
    print(f"  {label:<54} -> M_R^max = {mr_str} (min_lamH={mv:+.4f})")

print("\nDirect evaluation at M_R = 3.27e14 GeV vs 1.23e15 GeV (lam_Hp = 0.59, real portal, correct y_nu):")
for mr in [3.27e14, 1.23e15]:
    l_end, l_min, ynu_mr, lhp_max = run_2loop_rge(mr, 0.59, y_nu_factor=1.0, portal_real=True, mu_end=M_P_red)
    print(f"  M_R = {mr:.2e} GeV: y_nu(M_R)={ynu_mr:.4f}, lam_H(M_P)={l_end:+.5f}, min(lam_H)={l_min:+.5f}, max(lam_Hp)={lhp_max:.3f}")

print(f"\nDirect evaluation at M_R = 3.27e14 GeV vs 1.23e15 GeV (lam_Hp = 0.59, complex portal, correct y_nu):")
for mr in [3.27e14, 1.23e15]:
    l_end, l_min, ynu_mr, lhp_max = run_2loop_rge(mr, 0.59, y_nu_factor=1.0, portal_real=False, mu_end=M_P_red)
    print(f"  M_R = {mr:.2e} GeV: y_nu(M_R)={ynu_mr:.4f}, lam_H(M_P)={l_end:+.5f}, min(lam_H)={l_min:+.5f}, max(lam_Hp)={lhp_max:.3f}")

# Check exact y_nu^2 ratio between v=246.22 and v=174.10
yn2_correct = 2.0 * m_nu_atm * 3.27e14 / v_246**2
yn2_v174_no2 = m_nu_atm * 3.27e14 / v_174**2
yn2_v174_with2 = 2.0 * m_nu_atm * 3.27e14 / v_174**2
print(f"\ny_nu^2 normalization check at M_R = 3.27e14 GeV, m_nu = 0.05 eV:")
print(f"  2*m_nu*M_R / v_246^2 = {yn2_correct:.6f}  (y_nu = {np.sqrt(yn2_correct):.5f})")
print(f"    m_nu*M_R / v_174^2 = {yn2_v174_no2:.6f}  (y_nu = {np.sqrt(yn2_v174_no2):.5f}) [IDENTICAL]")
print(f"  2*m_nu*M_R / v_174^2 = {yn2_v174_with2:.6f}  (y_nu = {np.sqrt(yn2_v174_with2):.5f}) [FACTOR-OF-2 BUG in y_nu^2 -> 4x in y_nu^4!]")

print(f"\nTotal runtime: {time.time() - t0:.2f} s")
