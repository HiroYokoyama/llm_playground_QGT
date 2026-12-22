import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp

print("=" * 72)
print("WAVE 38 TRACK A10 — ADVERSARIAL FIRST-PRINCIPLES VERIFICATION SUITE")
print("=" * 72)

# ==============================================================================
# CONSTANTS (PDG / Standard Reference Values)
# ==============================================================================
M_P = 2.435e18      # Reduced Planck mass [GeV]
v_EW = 246.22       # Higgs VEV [GeV]
m_Z = 91.1876       # Z mass [GeV]
m_W = 80.377        # W mass [GeV]
m_H = 125.25        # Higgs mass [GeV]
m_t_default = 172.76
alpha_s_default = 0.1179
m_nu_atm = 0.05e-9  # Atmospheric neutrino mass scale [GeV] (0.05 eV)
m_nu_sol = 0.0086e-9

# ==============================================================================
# PART 1: PILLAR 1 — CROSS-SECTOR COUPLING VS CARTESIAN PRODUCT TEST
# ==============================================================================
print("\n[PILLAR 1] Cross-Sector Coupling & Factorizability Check")

def starobinsky_ns_r(N_star):
    """Leading + next-to-leading order Starobinsky R^2 predictions."""
    ns = 1.0 - 2.0 / N_star - 3.0 / (2.0 * N_star**2)
    ns_lo = 1.0 - 2.0 / N_star
    r = 12.0 / (N_star**2)
    return ns_lo, ns, r

print("Starobinsky R^2 (n_s, r) vs N_*:")
# P-ACT-LB reference: n_s = 0.9743 +/- 0.0034 (approx 2025 ACT DR6 + Planck + DESI/LB combined)
ns_pact = 0.9743
sig_pact = 0.0034
for N in [50, 55, 60, 65, 70, 75, 80]:
    ns_lo, ns_nlo, r = starobinsky_ns_r(N)
    z_lo = (ns_lo - ns_pact) / sig_pact
    z_nlo = (ns_nlo - ns_pact) / sig_pact
    print(f"  N*={N:2d}: n_s(LO)={ns_lo:.5f} ({z_lo:+.2f}σ), n_s(NLO)={ns_nlo:.5f} ({z_nlo:+.2f}σ), r={r:.5f}")

# Reheating shift Delta N_* from changing T_reh by factor R
# For Starobinsky standard reheating, T_reh ~ 3e9 GeV; for w_reh = 0, Delta N_* = (1/3) ln(T_reh / T_ref)
def delta_N_reh(T_reh, T_ref=3e9, w_reh=0.0):
    return (1.0 - 3.0 * w_reh) / (3.0 * (1.0 + w_reh)) * np.log(T_reh / T_ref)

print("\nReheating shift ΔN_* relative to T_ref = 3e9 GeV (w=0):")
for T in [1e5, 1e9, 1e12, 1e14]:
    dN = delta_N_reh(T)
    dns = 2.0 / (55.0**2) * dN
    print(f"  T_reh={T:.0e} GeV -> ΔN*={dN:+.2f}, Δn_s≈{dns:+.5f} ({dns/sig_pact:+.2f}σ)")

# Direct detection cross-section for real singlet scalar WIMP:
# L = -(1/2) lambda_HS |H|^2 S^2 -> effective Higgs-S-S coupling is lambda_HS * v
# sigma_SI = (lambda_HS^2 * f_N^2 * m_N^4) / (4 * pi * m_H^4 * (m_S + m_N)^2)
f_N = 0.30
m_N = 0.939 # GeV
GeV2_to_cm2 = 3.89379e-28

def sigma_SI_singlet(lam_HS, m_S):
    mu_r = m_N * m_S / (m_N + m_S)
    sigma_GeV2 = (lam_HS**2 * f_N**2 * mu_r**2 * m_N**2) / (4.0 * np.pi * m_H**4 * m_S**2)
    return sigma_GeV2 * GeV2_to_cm2

# Thermal relic scaling approx: Omega h^2 ~ 0.12 * (0.3 / (lam_HS * (1 TeV / m_S)))^2 for m_S >> m_H
# More precisely, <sigma v> ~ lam_HS^2 / (16 pi m_S^2) * 4 (to WW, ZZ, hh, tt)
def relic_lam_HS(m_S):
    # Canonical thermal freeze-out <sigma v> ~ 2.2e-26 cm^3/s ~ 1.85e-9 GeV^-2
    sigmav_target = 1.85e-9 # GeV^-2
    # S S -> hh + WW + ZZ (Goldstone equiv theorem: 4 real dof in H)
    # <sigma v> = lam_HS^2 / (8 * pi * m_S^2) for 4 real scalar modes (h, G0, G+, G-)
    return np.sqrt(sigmav_target * 8.0 * np.pi) * m_S

print("\nReal Singlet Scalar WIMP (Thermal Relic vs LZ-2024 approx & EW stability):")
print("  m_S [GeV] | λ_HS(relic) | σ_SI [cm^2]  | ~LZ limit [cm^2] | Ratio σ/LZ")
for m_S in [100, 300, 500, 1000, 2000, 3000, 5000]:
    lam = relic_lam_HS(m_S)
    sig = sigma_SI_singlet(lam, m_S)
    # Approximate LZ 2024/2025 upper bound curve (~2.2e-48 at 40 GeV, linear rise in m_S for m_S > 100 GeV)
    lz_lim = 2.2e-48 * (m_S / 40.0)
    print(f"  {m_S:9.0f} | {lam:11.4f} | {sig:12.2e} | {lz_lim:16.2e} | {sig/lz_lim:10.1f}x")

# ==============================================================================
# PART 2 & 3: SM 2-LOOP-CALIBRATED RGE + BOUNCE ACTION + TYPE-I SEESAW AUDIT
# ==============================================================================
print("\n[PILLAR 2 & 3] SM RGE, Bounce Action Sensitivity & Type-I Seesaw Audit")

def run_sm_rge(m_t=172.76, alpha_s=0.1179, m_H_in=125.25, M_R=None, m_nu=0.05e-9,
               lam_HS=0.0, m_S=1000.0, mu_max=1e19, n_pts=400):
    """
    2-loop-calibrated SM RGE in t = ln(mu / m_t), with optional:
      - Type-I seesaw single dominant RH neutrino (M_R, y_nu) above mu = M_R
      - Real singlet scalar portal (lam_HS) above mu = m_S
    Matching at mu = m_t follows Buttazzo et al. (2013) [1307.3536] polynomial fits.
    """
    # Buttazzo et al. (2013) MS-bar couplings at mu = m_t
    dm_t = m_t - 173.34
    dalpha = (alpha_s - 0.1184) / 0.0007
    dm_H = m_H_in - 125.15

    # Standard Buttazzo et al. central values at m_t=173.34, alpha_s=0.1184, m_H=125.15
    g1_0 = 0.35830 + 0.00011 * (dm_t) # U(1)_Y (non-GUT norm)
    g2_0 = 0.64779 + 0.00004 * (dm_t)
    g3_0 = 1.1666 + 0.00314 * dalpha - 0.00046 * dm_t
    yt_0 = 0.93690 + 0.00556 * dm_t - 0.00042 * dalpha
    lam_0 = 0.12604 + 0.00206 * dm_H - 0.00004 * dm_t

    y_nu_0 = np.sqrt(2.0 * m_nu * M_R) / v_EW if (M_R is not None and M_R > 0) else 0.0
    t_MR = np.log(M_R / m_t) if (M_R is not None and M_R > m_t) else 1e9
    t_mS = np.log(m_S / m_t) if (lam_HS != 0.0 and m_S > m_t) else 1e9

    def rhs(t, y):
        g1, g2, g3, yt, lam, ynu = y
        inv16pi2 = 1.0 / (16.0 * np.pi**2)
        inv16pi2_2 = inv16pi2**2

        ynu_eff = ynu if t >= t_MR else 0.0
        lamHS_eff = lam_HS if t >= t_mS else 0.0

        # 1-loop beta functions
        b1_1 = (41.0 / 6.0) * g1**3
        b2_1 = (-19.0 / 6.0) * g2**3
        b3_1 = -7.0 * g3**3

        byt_1 = yt * (9.0 / 2.0 * yt**2 + ynu_eff**2 - 8.0 * g3**2 - 9.0 / 4.0 * g2**2 - 17.0 / 12.0 * g1**2)
        bynu_1 = ynu_eff * (5.0 / 2.0 * ynu_eff**2 + 3.0 * yt**2 - 9.0 / 4.0 * g2**2 - 3.0 / 4.0 * g1**2)

        blam_1 = (24.0 * lam**2
                  - (9.0 * g2**2 + 3.0 * g1**2) * lam
                  + 3.0 / 8.0 * (2.0 * g2**4 + (g2**2 + g1**2)**2)
                  + 4.0 * (3.0 * yt**2 + ynu_eff**2) * lam
                  - 2.0 * (3.0 * yt**4 + ynu_eff**4)
                  + 0.5 * lamHS_eff**2)

        # Leading 2-loop SM beta functions (Machacek-Vaughn / Buttazzo et al.)
        b1_2 = g1**3 * (199.0/18.0 * g1**2 + 9.0/2.0 * g2**2 + 44.0/3.0 * g3**2 - 17.0/6.0 * yt**2)
        b2_2 = g2**3 * (3.0/2.0 * g1**2 + 35.0/6.0 * g2**2 + 12.0 * g3**2 - 3.0/2.0 * yt**2)
        b3_2 = g3**3 * (11.0/6.0 * g1**2 + 9.0/2.0 * g2**2 - 26.0 * g3**2 - 2.0 * yt**2)

        byt_2 = yt * (-12.0 * yt**4 + yt**2 * (36.0 * g3**2 + 225.0/16.0 * g2**2 + 131.0/16.0 * g1**2 - 12.0 * lam)
                      + 6.0 * lam**2 - 108.0 * g3**4 - 23.0/4.0 * g2**4 + 1187.0/216.0 * g1**4
                      + 9.0 * g3**2 * g2**2 + 19.0/9.0 * g3**2 * g1**2 - 3.0/4.0 * g2**2 * g1**2)

        blam_2 = (-312.0 * lam**3
                  - 144.0 * lam**2 * yt**2 + 36.0 * lam**2 * (3.0 * g2**2 + g1**2)
                  - 3.0 * lam * yt**4 + 80.0 * lam * yt**2 * g3**2
                  + lam * (225.0/8.0 * yt**2 * g2**2 + 85.0/8.0 * yt**2 * g1**2)
                  - lam * (73.0/8.0 * g2**4 - 39.0/4.0 * g2**2 * g1**2 - 629.0/24.0 * g1**4)
                  + 30.0 * yt**6 - 32.0 * yt**4 * g3**2 - 8.0/3.0 * yt**4 * g1**2
                  - 9.0/4.0 * yt**2 * g2**4 + 21.0/2.0 * yt**2 * g2**2 * g1**2 - 19.0/4.0 * yt**2 * g1**4
                  + 305.0/16.0 * g2**6 - 289.0/48.0 * g2**4 * g1**2 - 559.0/48.0 * g2**2 * g1**4 - 379.0/48.0 * g1**6)

        return [
            inv16pi2 * b1_1 + inv16pi2_2 * b1_2,
            inv16pi2 * b2_1 + inv16pi2_2 * b2_2,
            inv16pi2 * b3_1 + inv16pi2_2 * b3_2,
            inv16pi2 * byt_1 + inv16pi2_2 * byt_2,
            inv16pi2 * blam_1 + inv16pi2_2 * blam_2,
            inv16pi2 * bynu_1,
        ]

    t_max = np.log(mu_max / m_t)
    t_eval = np.linspace(0.0, t_max, n_pts)
    y0 = [g1_0, g2_0, g3_0, yt_0, lam_0, y_nu_0]
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
    mu = m_t * np.exp(sol.t)
    lam = sol.y[4]

    # Find instability scale (first zero crossing)
    idx_neg = np.where(lam < 0)[0]
    mu_inst = mu[idx_neg[0]] if len(idx_neg) > 0 else np.inf
    lam_min = np.min(lam)
    mu_min = mu[np.argmin(lam)]
    # Bounce action S_B = 8 pi^2 / (3 |lam_min|)
    S_B_min = (8.0 * np.pi**2) / (3.0 * abs(lam_min)) if lam_min < 0 else np.inf
    return mu, lam, mu_inst, lam_min, mu_min, S_B_min, y_nu_0

print("\nSM Vacuum Instability & Bounce Action Sensitivity (m_t, α_s):")
print("  Case                          | μ_inst [GeV] | λ_min    | μ_min [GeV] | S_B(min)")
cases = [
    ("Central (172.76, 0.1179)", 172.76, 0.1179, 125.25),
    ("m_t - 0.5 GeV (172.26)", 172.26, 0.1179, 125.25),
    ("m_t + 0.5 GeV (173.26)", 173.26, 0.1179, 125.25),
    ("m_t + 1.0 GeV (173.76)", 173.76, 0.1179, 125.25),
    ("α_s + 0.001 (0.1189)", 172.76, 0.1189, 125.25),
    ("α_s - 0.001 (0.1169)", 172.76, 0.1169, 125.25),
    ("PDG old (173.34, 0.1184)", 173.34, 0.1184, 125.15),
]
for label, mt, as_, mh in cases:
    _, _, mu_inst, lam_min, mu_min, S_B, _ = run_sm_rge(mt, as_, mh)
    mu_i_str = f"{mu_inst:.2e}" if np.isfinite(mu_inst) else "STABLE"
    sb_str = f"{S_B:.1f}" if np.isfinite(S_B) else "inf"
    print(f"  {label:29s} | {mu_i_str:12s} | {lam_min:+.5f} | {mu_min:.2e}   | {sb_str}")

# Type-I Seesaw Audit
print("\nType-I Seesaw Audit (m_ν = 0.05 eV, single dominant RH ν at M_R):")
print("  M_R [GeV] | y_ν(M_R) | μ_inst [GeV] | λ_min    | μ_min [GeV] | S_B(min)")
for M_R in [1e-5, 1e6, 1e10, 1e12, 1e13, 3e13, 5e13, 1e14, 3e14]:
    if M_R < 1.0:
        # keV sterile neutrino (10 keV = 1e-5 GeV)
        y_nu = np.sqrt(2.0 * m_nu_atm * M_R) / v_EW
        _, _, mu_inst, lam_min, mu_min, S_B, _ = run_sm_rge(172.76, 0.1179, 125.25, M_R=None)
        print(f"  {M_R:9.1e} | {y_nu:8.2e} | {mu_inst:.2e}   | {lam_min:+.5f} | {mu_min:.2e}   | {S_B:.1f}  (keV sterile, negligible RGE)")
    else:
        _, _, mu_inst, lam_min, mu_min, S_B, y_nu = run_sm_rge(172.76, 0.1179, 125.25, M_R=M_R, m_nu=m_nu_atm)
        print(f"  {M_R:9.1e} | {y_nu:8.4f} | {mu_inst:.2e}   | {lam_min:+.5f} | {mu_min:.2e}   | {S_B:.1f}")

# Singlet stabilization threshold check (at central m_t = 172.76, m_S = 1000 GeV)
print("\nSinglet Portal λ_HS required for λ_H(μ) > 0 up to M_P (m_S = 1 TeV):")
for lam_HS in [0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:
    _, _, mu_inst, lam_min, mu_min, S_B, _ = run_sm_rge(172.76, 0.1179, 125.25, lam_HS=lam_HS, m_S=1000.0)
    mu_i_str = f"{mu_inst:.2e}" if np.isfinite(mu_inst) else "STABLE"
    print(f"  λ_HS={lam_HS:.2f}: μ_inst={mu_i_str:10s}, λ_min={lam_min:+.5f}")

# ==============================================================================
# PART 4: NON-PERTURBATIVE CUTOFF & GRAVITATIONAL INSTANTON / GB CHECKS
# ==============================================================================
print("\n[PILLAR 2] UV Cutoff Λ_UV = M_P / ξ_H & Inflationary Scale Comparison")
M_scalaron = 1.3e-5 * M_P # ~ 3.2e13 GeV
H_inf_star = M_scalaron / 2.0 # ~ 1.6e13 GeV
print(f"  Starobinsky scalaron mass M = {M_scalaron:.2e} GeV, H_inf ≈ {H_inf_star:.2e} GeV")
for xi_H in [0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4]:
    lam_uv = M_P / xi_H if xi_H > 0 else M_P
    m_eff_dS = np.sqrt(12.0 * xi_H) * H_inf_star
    ratio = lam_uv / H_inf_star
    print(f"  ξ_H={xi_H:7.1f}: Λ_UV={lam_uv:.2e} GeV (Λ_UV/H_inf={ratio:8.1f}), m_eff(dS)/H_inf={m_eff_dS/H_inf_star:5.2f}")

# ==============================================================================
# PART 5: PILLAR 5 — STEALTH MODEL PRE-2050 FALSIFICATION TEST
# ==============================================================================
print("\n[PILLAR 5] Stealth Model Check (R^2 + ξ_H~10 + Freeze-in FIMP / keV sterile ν)")
# Check freeze-in FIMP coupling and resulting direct detection cross section
lam_fimp = 1e-11
m_fimp = 100.0 # GeV
sig_fimp = sigma_SI_singlet(lam_fimp, m_fimp)
darwin_lim = 1e-49 # optimistic 2040s Darwin/XLZD floor [cm^2] at 100 GeV
print(f"  FIMP (m_S={m_fimp} GeV, λ_HS={lam_fimp:.1e}): σ_SI={sig_fimp:.2e} cm^2 (vs Darwin/XLZD ~{darwin_lim:.1e} cm^2 -> {sig_fimp/darwin_lim:.1e}x BELOW floor!)")

# Check Starobinsky R^2 + non-minimal Higgs (xi_H = 10) effective potential during inflation
# and tensor-to-scalar ratio r
for N in [55, 60, 62, 65]:
    ns_lo, ns_nlo, r = starobinsky_ns_r(N)
    print(f"  R^2+ξ_H (N*={N}): n_s={ns_nlo:.4f}, r={r:.5f} (LiteBIRD σ(r)~1e-3 detects r={r:.4f} at {r/1e-3:.1f}σ!)")
print("  NOTE: LiteBIRD/CMB-S4 *does* detect r~0.003-0.004 at 3-4σ -> wait: what about")
print("  lower-scale α-attractor (α=0.1) or T-model or hilltop/curvaton with r ~ 1e-4?")
for alpha_attr in [1.0, 0.3, 0.1, 0.03]:
    N = 60.0
    ns = 1.0 - 2.0 / N
    r = 12.0 * alpha_attr / N**2
    print(f"  α-attractor (α={alpha_attr:4.2f}, N*=60): n_s={ns:.4f}, r={r:.5f} (LiteBIRD SNR≈{r/1e-3:.2f}σ)")

# ==============================================================================
# PART 6: SYMPY CHECK — EXACT FACTORIZATION & FARKAS-LIKE LINEAR CONSTRAINT
# ==============================================================================
print("\n[SYMPY CHECK] Exact Symbolic Structure of Gauge-Invariant / Portal Couplings")
lam_H, lam_HS, g1, g2, yt, ynu = sp.symbols('lambda_H lambda_HS g1 g2 y_t y_nu', real=True, positive=True)
beta_lam_1loop = (24*lam_H**2 - (9*g2**2 + 3*g1**2)*lam_H + sp.Rational(3,8)*(2*g2**4 + (g2**2+g1**2)**2)
                  + 4*(3*yt**2 + ynu**2)*lam_H - 2*(3*yt**4 + ynu**4) + sp.Rational(1,2)*lam_HS**2)
d_beta_d_ynu = sp.diff(beta_lam_1loop, ynu)
d_beta_d_lamHS = sp.diff(beta_lam_1loop, lam_HS)
print("  ∂β_λH/∂y_ν  =", sp.simplify(d_beta_d_ynu), " (NEGATIVE when y_ν^2 > 2 λ_H!)")
print("  ∂β_λH/∂λ_HS =", sp.simplify(d_beta_d_lamHS), " (strictly POSITIVE -> stabilizes)")
print("\nAUDIT SCRIPT COMPLETE.")
