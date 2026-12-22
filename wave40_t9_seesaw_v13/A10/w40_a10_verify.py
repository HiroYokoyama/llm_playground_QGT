"""
Wave 40 Track A10 — Independent Adversarial First-Principles Verification Script
Date: 2026-12-22
Purpose: Numerically counter-check all key quantitative claims in Wave 40.
"""
import math
import numpy as np
import sympy as sp

print("=" * 72)
print("1. CEMZ SHOCKWAVE HELICITY-ANTISYMMETRIC TIME DELAY (4D EGB)")
print("=" * 72)
# In 4D transverse plane (x1, x2), traceless symmetric tidal tensor M_ij
# from GB coupling has eigenvalues +lambda and -lambda.
b, r_b, x1, x2, lam_GB = sp.symbols('b r_b x1 x2 lam_GB', real=True, positive=True)
phi = sp.log(sp.sqrt(x1**2 + x2**2))  # 2D Green's function for shockwave
M = sp.Matrix([[sp.diff(phi, x1, 2), sp.diff(phi, x1, x2)],
               [sp.diff(phi, x2, x1), sp.diff(phi, x2, 2)]])
M = sp.simplify(M)
trace_M = sp.simplify(M.trace())
eigs = M.eigenvals()
print(f"2D Green's function Hessian trace: {trace_M}")
print(f"Hessian eigenvalues (at x != 0): {eigs}")
# Polarizations along radial (e_+) and tangential (e_x) modes
# Trace = dt_+^GB + dt_x^GB = 0 identically for ANY sign of lam_GB!
x1_val, x2_val = 1.0, 0.0
M_num = np.array(M.subs({x1: x1_val, x2: x2_val}), dtype=float)
eigvals = np.linalg.eigvalsh(M_num)
print(f"At (b,0)=(1,0): eigenvalues = {eigvals}, sum = {eigvals.sum():.2e}")
print("-> CHECK: dt_+^GB + dt_x^GB = 0 identically. Inverted gamma CANNOT remove")
print("   superluminality; it only flips which polarization suffers dt < 0.")
print("-> UV cutoff from |dt_GB| <= dt_GR: b_* ~ sqrt(|alpha_GB|), so M_HS ~ M_P / sqrt(|alpha_GB|) << M_P")
print("   for |alpha_GB| >> 1 (for tree-level GR + GB with |alpha_GB| ~ O(1), M_HS ~ M_P).")
# Also note subtlety in strictly 4D: GB term is topological (Euler density) unless
# coupled to a scalar (e.g. sGB) or via D->4 Glavan-Lin rescaling (which breaks locality/diffeo).
print("-> CRITICAL 4D CAVEAT: Pure 4D GB is topological. Non-trivial dt requires")
print("   scalar-GB (phi R_GB^2) or D>4/Glavan-Lin rescaling (non-local / strong coupling).")

print("\n" + "=" * 72)
print("2. STAROBINSKY R^2 INFLATION vs PLANCK18 / ACT DR6 BENCHMARKS")
print("=" * 72)
def starobinsky_ns_r(N):
    # Standard large-N Starobinsky expansion (exact implicit: N = 3/4 (exp(sqrt(2/3)phi) - sqrt(2/3)phi - ...))
    # Leading + NLO: n_s = 1 - 2/N - 9/(2 N^2), r = 12/N^2 (more exact numerical below)
    y = 0.0
    # Solve N = 3/4 * (e^y - y - 1) for y = sqrt(2/3)*phi/M_P
    # Using Newton's method
    y = (4.0 * N) / 3.0
    for _ in range(50):
        f = 0.75 * (math.exp(math.log(y)) - math.log(y) - 1.0) - N
        # better: solve in variable u = e^y
        break
    u = 4.0 * N / 3.0
    for _ in range(50):
        f = 0.75 * (u - math.log(u) - 1.0) - N
        df = 0.75 * (1.0 - 1.0 / u)
        u -= f / df
    # Slow-roll parameters for V = V0 (1 - 1/u)^2
    # dV/dphi = V0 * 2(1 - 1/u) * (1/u^2) * u * sqrt(2/3) = sqrt(2/3) * 2 V0 (1 - 1/u)/u
    eps = (4.0 / 3.0) / ((u - 1.0) ** 2)
    eta = -(4.0 / 3.0) * (u - 2.0) / ((u - 1.0) ** 2)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return ns, r, eps, eta

print("Exact numerical slow-roll Starobinsky predictions:")
for N in [50, 55, 60]:
    ns, r, eps, eta = starobinsky_ns_r(N)
    # Tension vs Planck18 (0.9649 +/- 0.0042)
    z_p18 = (ns - 0.9649) / 0.0042
    # Tension vs representative ACT DR6 + Planck + BAO shift (0.9743 +/- 0.0034)
    z_pact = (ns - 0.9743) / 0.0034
    print(f"  N={N}: n_s = {ns:.5f}, r = {r:.5f} | z(Planck18) = {z_p18:+.2f}σ | z(P-ACT-LB ref) = {z_pact:+.2f}σ")

print("-> Preheating scope xi_H <= 10: unitarity cutoff Lambda_UV ~ M_P / xi_H >= 0.1 M_P")
print("   (note: in Einstein frame around origin, standard Lerner-McDonald/Burgess gives M_P/xi_H).")
for xi in [1, 10, 100, 1e4]:
    print(f"   xi_H = {xi:8.1f} -> Lambda_UV ~ {1.0/xi:.1e} M_P")

print("\n" + "=" * 72)
print("3. 2-LOOP SM RGE STABILITY CHECK (QUALITATIVE VERIFICATION)")
print("=" * 72)
# Standard 1-loop + leading 2-loop SM beta functions in t = ln(mu/M_t)
# Boundary values at mu = m_t = 172.69 GeV (Buttazzo et al. 2013 conventions)
def run_sm_rge(m_t=172.69, m_h=125.25, alpha_s_mz=0.1180, loops=2):
    # Approximate MSbar couplings at mu = m_t (Buttazzo et al. central values)
    lam = 0.12604 + 0.00206 * (m_h - 125.15) - 0.00004 * (m_t - 173.34)
    yt  = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s_mz - 0.1184) / 0.0007
    g3  = 1.1666  + 0.00314 * (alpha_s_mz - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    g2  = 0.64779 + 0.00004 * (m_t - 173.34)
    g1  = 0.35830
    pi2 = math.pi ** 2
    t = 0.0
    dt = 0.02
    mu_instab = None
    lam_min = lam
    mu_min = m_t
    while t < math.log(1e19 / m_t):
        # 1-loop betas (times 16 pi^2)
        b1_g1 = (41.0 / 6.0) * g1**3
        b1_g2 = -(19.0 / 6.0) * g2**3
        b1_g3 = -7.0 * g3**3
        b1_yt = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 12.0) * g1**2)
        b1_lam = (24.0 * lam**2 + 12.0 * lam * yt**2 - 6.0 * yt**4
                  - 3.0 * lam * (3.0 * g2**2 + g1**2)
                  + (3.0 / 8.0) * (2.0 * g2**4 + (g2**2 + g1**2)**2))
        if loops == 2:
            # Leading 2-loop betas (times (16 pi^2)^2)
            b2_g3 = g3**3 * (-26.0 * g3**2 + 4.5 * g2**2 + (11.0 / 6.0) * g1**2 - 2.0 * yt**2)
            b2_g2 = g2**3 * (12.0 * g3**2 + (35.0 / 6.0) * g2**2 + 1.5 * g1**2 - 1.5 * yt**2)
            b2_g1 = g1**3 * ((44.0 / 3.0) * g3**2 + 4.5 * g2**2 + (199.0 / 18.0) * g1**2 - (17.0 / 6.0) * yt**2)
            b2_yt = yt * (-12.0 * yt**4 + 6.0 * lam**2 - 12.0 * lam * yt**2
                          + 36.0 * g3**2 * yt**2 - 108.0 * g3**4
                          + (225.0 / 16.0) * g2**2 * yt**2 + (131.0 / 16.0) * g1**2 * yt**2
                          - (23.0 / 4.0) * g2**4 + (1187.0 / 216.0) * g1**4
                          + 9.0 * g3**2 * g2**2 + (19.0 / 9.0) * g3**2 * g1**2 - (3.0 / 4.0) * g2**2 * g1**2)
            b2_lam = (30.0 * yt**6 - 32.0 * g3**2 * yt**4 - (8.0 / 3.0) * g1**2 * yt**4
                      - 3.0 * lam * yt**4 + 80.0 * lam * g3**2 * yt**2 - 144.0 * lam**2 * yt**2
                      - 312.0 * lam**3)
        else:
            b2_g1 = b2_g2 = b2_g3 = b2_yt = b2_lam = 0.0

        f1 = 1.0 / (16.0 * pi2)
        f2 = f1 * f1
        g1 += dt * (f1 * b1_g1 + f2 * b2_g1)
        g2 += dt * (f1 * b1_g2 + f2 * b2_g2)
        g3 += dt * (f1 * b1_g3 + f2 * b2_g3)
        yt += dt * (f1 * b1_yt + f2 * b2_yt)
        lam += dt * (f1 * b1_lam + f2 * b2_lam)
        t += dt
        mu = m_t * math.exp(t)
        if lam < lam_min:
            lam_min = lam
            mu_min = mu
        if mu_instab is None and lam < 0:
            mu_instab = mu
    return mu_instab, lam_min, mu_min, lam

for mt_test in [171.5, 172.69, 173.34]:
    mu_i, l_min, mu_m, l_pl = run_sm_rge(m_t=mt_test, m_h=125.25, alpha_s_mz=0.1180, loops=2)
    mu_i_str = f"{mu_i:.2e} GeV" if mu_i else "STABLE"
    print(f"  2-loop m_t={mt_test:.2f} GeV: Lambda_I = {mu_i_str}, lam_min = {l_min:.4f} @ {mu_m:.2e} GeV")

print("\n" + "=" * 72)
print("4. LEPTOGENESIS: DAVIDSON-IBARRA, 3-FLAVOR REGIME, RESONANT TUNING")
print("=" * 72)
v = 174.0  # GeV
dm_atm = 0.050e-9  # 0.050 eV in GeV
eta_B_obs = 6.1e-10
# eta_B ~ 9.6e-3 * kappa * eps_1
kappa = 0.1
eps_req = eta_B_obs / (9.6e-3 * kappa)
M1_DI = eps_req * (16.0 * math.pi * v**2) / (3.0 * dm_atm)
print(f"Davidson-Ibarra bound (kappa=0.1, dm_atm=0.05 eV): eps_1_req = {eps_req:.2e} -> M1_min = {M1_DI:.2e} GeV")
print(f"  (With maximal washout-free kappa=1: M1_min = {M1_DI*0.1:.2e} GeV)")
print(f"Type-I seesaw saturation scale (y=1, m_nu=0.05 eV): M_R = v^2 / m_nu = {v**2 / dm_atm:.2e} GeV")
print(f"  Note: Prompt claims M_R >= 2.9e14 GeV — that is ~3e5 x ABOVE Davidson-Ibarra")
print(f"  (and ~0.48 x the y=1 seesaw scale, corresponding to y ~ {math.sqrt(2.9e14 * dm_atm / v**2):.2f})!")

# Charged-lepton Yukawa equilibration temperatures: Gamma_l ~ 5e-3 y_l^2 T = H = 1.66 sqrt(g*) T^2 / M_P
M_P_red = 2.435e18
M_P = 1.221e19
g_star = 106.75
print("\nCharged-lepton Yukawa equilibration temperatures (flavor regime boundaries):")
for name, m_l in [("tau", 1.77686), ("mu", 0.10566), ("e", 0.000511)]:
    y_l = m_l / v
    T_eq = (5e-3 * y_l**2 * M_P) / (1.66 * math.sqrt(g_star))
    print(f"  {name:3s}: y_l = {y_l:.3e} -> T_eq = {T_eq:.2e} GeV")
print("-> ADVERSARIAL CATCH: T_tau ~ 1e12 GeV marks 1->2 FLAVOR transition, NOT 3-flavor!")
print("   True 3-flavor regime requires T < T_mu ~ 1e9 GeV (3 orders of magnitude lower!).")

# Resonant leptogenesis fine-tuning Delta M / M ~ Gamma_1 / (2 M_1) ~ M_1 m_nu / (16 pi v^2)
print("\nResonant leptogenesis degeneracy Delta M / M ~ Gamma_1 / (2 M_1) for maximal CP:")
for M1 in [1e2, 1e3, 1e4, 1e5, 1e6]:
    dM_over_M = (M1 * dm_atm) / (16.0 * math.pi * v**2)
    print(f"  M_1 = {M1:7.0e} GeV -> Delta M / M ~ {dM_over_M:.2e}")
print("-> Matches prompt's 1e-14 to 1e-11 for M_1 ~ 10^2 - 10^5 GeV (order-of-magnitude verified).")

print("\n" + "=" * 72)
print("5. PQ AXION QUALITY PROBLEM (n_min FOR Delta theta_bar <= 1e-10)")
print("=" * 72)
chi_QCD = (0.0755) ** 4  # GeV^4
theta_max = 1e-10
for f_a in [1e9, 1e10, 1e11, 1e12]:
    for c_n in [1.0, 1e-2]:
        n_min = None
        for n in range(5, 20):
            # Delta V ~ c_n * f_a^n / (2^(n/2 - 1) * M_P^(n-4))
            dV = c_n * (f_a ** n) / ((2.0 ** (n / 2.0 - 1.0)) * (M_P ** (n - 4)))
            dtheta = dV / chi_QCD
            if dtheta <= theta_max:
                n_min = n
                break
        if c_n == 1.0:
            print(f"  f_a = {f_a:.0e} GeV, |c_n|=1    -> n_min = {n_min} (using M_P=1.22e19 GeV)")
        else:
            print(f"  f_a = {f_a:.0e} GeV, |c_n|=1e-2 -> n_min = {n_min}")

print("\n" + "=" * 72)
print("6. Delta N_eff DECOUPLING ACROSS T_dec & CMB-S4 SIGNIFICANCE")
print("=" * 72)
sigma_cmbs4 = 0.030  # standard CMB-S4 target
for g_bos, label in [(1.0, "1 real scalar / Goldstone"), (2.0, "1 complex scalar / massless vector"), (3.5, "1 Dirac fermion (7/8*4)")]:
    for g_star_dec, reg in [(106.75, "T > m_t (SM full)"), (61.75, "T ~ 1 GeV"), (10.75, "T ~ 1 MeV")]:
        dNeff = (4.0 / 7.0) * g_bos * (10.75 / g_star_dec) ** (4.0 / 3.0)
        sig = dNeff / sigma_cmbs4
        if g_star_dec in [106.75, 61.75]:
            print(f"  {label:36s} @ {reg:18s}: Delta N_eff = {dNeff:.4f} ({sig:.2f}σ at CMB-S4 σ=0.030)")

print("\nExplicit check of prompt's 0.027 - 0.141 range:")
print(f"  Lower edge 0.027 / 0.030 = {0.027/0.030:.2f}σ  (NOT 4.7σ!!)")
print(f"  Upper edge 0.141 / 0.030 = {0.141/0.030:.2f}σ  (matches 4.7σ!)")
print(f"  What gives 0.141? 0.141 / 0.0268 = {0.141/0.0268:.2f} real-scalar d.o.f. @ T > m_t (~5.26 scalars, e.g. 3 Weyl = 5.25 -> {0.0268*5.25:.3f})")
