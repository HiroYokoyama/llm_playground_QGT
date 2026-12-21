import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from scipy.special import gamma
import sympy as sp

print("=" * 80)
print("1. 4D EINSTEIN-HILBERT FRG FLOW (LITIM REGULATOR, TYPE Ia, d=4, harmonic gauge)")
print("=" * 80)

# Standard Litim optimized cutoff threshold functions:
# Phi^p_n(w) = 1 / (Gamma(n+1) * (1 + w))
# tilde_Phi^p_n(w) = 1 / (Gamma(n+2) * (1 + w))
# (Litim 2001/2004; Codello-Percacci-Rahmede 2009, Ann. Phys. 324, 414)
def Phi(p, n, w):
    return 1.0 / (gamma(n + 1) * (1.0 + w))

def tilde_Phi(p, n, w):
    return 1.0 / (gamma(n + 2) * (1.0 + w))

# Standard 4D Einstein-Hilbert coefficients (Reuter 1998 / Litim 2004 / CPR 2009):
# In d=4, Feynman-de Donder gauge (alpha=1, beta=1), Type Ia cutoff:
# B1(lam) = (1/(3*pi)) * [5*Phi^1_1(-2*lam) - 18*Phi^2_2(-2*lam) - 4*Phi^1_1(0) - 6*Phi^2_2(0)]
# B2(lam) = -(1/(6*pi)) * [5*tPhi^1_1(-2*lam) - 18*tPhi^2_2(-2*lam)]
#
# Note: with exact CPR (2009) Eq. (45)-(48) / Reuter-Saueressig (2012) Eq. (3.11)-(3.13):
# Phi^1_1(w) = 1/(1+w), Phi^2_2(w) = 1/(2*(1+w)), tPhi^1_1(w) = 1/(2*(1+w)), tPhi^2_2(w) = 1/(6*(1+w))
# Phi^1_2(w) = 1/(2*(1+w)), tPhi^1_2(w) = 1/(6*(1+w))
# Check: 5*Phi^1_1(w) - 18*Phi^2_2(w) = 5/(1+w) - 9/(1+w) = -4/(1+w) ... wait!
# Let's check Reuter (1998) / Litim (2004, PRL 92, 201301) coefficients:
# Litim (2004) PRL 92, 201301 uses:
#   eta_N = g * B1 / (1 - g * B2)
#   B1 = (1/(3*pi)) * [ 5/(1-2*lam) - 9/(1-2*lam)^2 - 7 ]  <-- note the (1-2*lam)^2 for p=2!
# AH! Phi^p_n(w) = (1/Gamma(n+1)) * 1/(1+w)^p! NOT 1/(1+w)!
# Right! Because int_0^1 y^{n-1} / (y + w)^p dy gives 1/(1+w)^p for Litim!

def Phi_litim(p, n, w):
    return 1.0 / (gamma(n + 1) * (1.0 + w)**p)

def tilde_Phi_litim(p, n, w):
    return 1.0 / (gamma(n + 2) * (1.0 + w)**p)

def B1(lam):
    # Reuter (1998) / Litim (2004) / Codello-Percacci-Rahmede (2009) d=4 Type Ia
    # (1/(3*pi)) * [5*Phi^1_1(-2l) - 18*Phi^2_2(-2l) - 4*Phi^1_1(0) - 6*Phi^2_2(0)]
    return (1.0 / (3.0 * np.pi)) * (
        5.0 * Phi_litim(1, 1, -2.0 * lam)
        - 18.0 * Phi_litim(2, 2, -2.0 * lam)
        - 4.0 * Phi_litim(1, 1, 0.0)
        - 6.0 * Phi_litim(2, 2, 0.0)
    )

def B2(lam):
    # -(1/(6*pi)) * [5*tPhi^1_1(-2l) - 18*tPhi^2_2(-2l)]
    return -(1.0 / (6.0 * np.pi)) * (
        5.0 * tilde_Phi_litim(1, 1, -2.0 * lam)
        - 18.0 * tilde_Phi_litim(2, 2, -2.0 * lam)
    )

def eta_N(g, lam):
    b1 = B1(lam)
    b2 = B2(lam)
    return (g * b1) / (1.0 - g * b2)

def betas(g, lam):
    eta = eta_N(g, lam)
    bg = (2.0 + eta) * g
    # beta_lambda = (eta - 2)*lam + (g/(2*pi)) * [10*Phi^1_2(-2l) - 8*Phi^1_2(0) - 5*eta*tPhi^1_2(-2l)]
    blam = (eta - 2.0) * lam + (g / (2.0 * np.pi)) * (
        10.0 * Phi_litim(1, 2, -2.0 * lam)
        - 8.0 * Phi_litim(1, 2, 0.0)
        - 5.0 * eta * tilde_Phi_litim(1, 2, -2.0 * lam)
    )
    return np.array([bg, blam])

# Verify closed-form algebraic expressions of B1(lam), B2(lam)
lam_s = sp.Symbol('lambda', real=True)
B1_expr = sp.simplify((1 / (3 * sp.pi)) * (
    5 / (1 - 2*lam_s) - 9 / (1 - 2*lam_s)**2 - 4 - 3
))
B2_expr = sp.simplify(-(1 / (6 * sp.pi)) * (
    5 / (2 * (1 - 2*lam_s)) - 3 / (1 - 2*lam_s)**2
))
print("Exact B1(lambda) =", B1_expr)
print("Exact B2(lambda) =", B2_expr)
print("Check at lam=0: B1(0) =", float(B1_expr.subs(lam_s, 0)), "vs numeric", B1(0.0))
print("Check at lam=0: B2(0) =", float(B2_expr.subs(lam_s, 0)), "vs numeric", B2(0.0))

# Solve for NGFP (Reuter UV fixed point)
sol = root(lambda x: betas(x[0], x[1]), [0.7, 0.2], tol=1e-14)
g_star, lam_star = sol.x
eta_star = eta_N(g_star, lam_star)
print(f"\nNon-Gaussian Fixed Point (NGFP, Type Ia Litim, d=4):")
print(f"  g_*      = {g_star:.10f}")
print(f"  lambda_* = {lam_star:.10f}")
print(f"  g_* * lambda_* = {g_star * lam_star:.10f}")
print(f"  eta_N(g_*, lambda_*) = {eta_star:.10f}")
print(f"  residuals |beta| = {np.linalg.norm(betas(g_star, lam_star)):.2e}")

# Also solve symbolically with SymPy for exact verification!
g_s = sp.Symbol('g', real=True)
eta_s = (g_s * B1_expr) / (1 - g_s * B2_expr)
bg_s = (2 + eta_s) * g_s
blam_s = (eta_s - 2) * lam_s + (g_s / (2 * sp.pi)) * (
    5 / (1 - 2*lam_s) - 4 - 5 * eta_s / (6 * (1 - 2*lam_s))
)

# Stability matrix M_ij = d(beta_i) / d(g_j) at NGFP
J_funcs = [
    [sp.diff(bg_s, g_s), sp.diff(bg_s, lam_s)],
    [sp.diff(blam_s, g_s), sp.diff(blam_s, lam_s)],
]
M = np.array([[float(J_funcs[i][j].subs({g_s: g_star, lam_s: lam_star})) for j in range(2)] for i in range(2)])
eigvals, eigvecs = np.linalg.eig(M)
# Standard AS convention: critical exponents theta_i = -eig(M)
thetas = -eigvals

print("\nStability matrix M_ij = d(beta_i)/d(g_j)|_*:")
print(f"  M = [[{M[0,0]:+.8f}, {M[0,1]:+.8f}],")
print(f"       [{M[1,0]:+.8f}, {M[1,1]:+.8f}]]")
print(f"  Eigenvalues of M:  {eigvals[0].real:+.8f} {eigvals[0].imag:+.8f}i,  {eigvals[1].real:+.8f} {eigvals[1].imag:+.8f}i")
print(f"  Critical exponents theta = -eig(M):")
print(f"    theta_1 = {thetas[0].real:+.8f} {thetas[0].imag:+.8f}i")
print(f"    theta_2 = {thetas[1].real:+.8f} {thetas[1].imag:+.8f}i")
print(f"    (Re(theta) > 0 => both directions UV-attractive!)")

# Integrate RG trajectories from near UV FP (t=0 -> t<0 towards IR)
# Note: in t = ln(k/k0), UV is t -> +inf, IR is t -> -inf.
# To flow from UV to IR, we integrate backwards (decreasing t) starting near NGFP.
def rhs(t, y):
    g, lam = y
    if g <= 0 or lam >= 0.499:
        return [0.0, 0.0]
    return betas(g, lam)

def event_pole(t, y):
    return 0.495 - y[1]
event_pole.terminal = True

def event_g_small(t, y):
    return y[0] - 1e-8
event_g_small.terminal = True

# Perturbations around (g_*, lam_*) to get Type Ia (lam_IR < 0), IIa (separatrix lam_IR -> 0), IIIa (lam_IR > 0 -> hits lam=1/2)
# Compute trajectories starting at t = +4 down to t = -6
trajectories = {
    "Type Ia (neg. IR Lambda)": (g_star - 0.015, lam_star - 0.015),
    "Type IIa (near-separatrix)": (g_star - 0.015, lam_star + 0.002),
    "Type IIIa (pos. IR Lambda)": (g_star + 0.010, lam_star + 0.015),
}

print("\nRG Trajectories (sampled from UV t=+4.0 toward IR t=-4.0):")
# Lauscher-Reuter (2005, JHEP 10 (2005) 050) spectral dimension:
# At NGFP, anomalous dimension eta_N = -2 => graviton propagator ~ p^{-(2 - eta_N)} = p^{-4}
# In d=4: d_s(k) = 2*d / (2 - eta_N(k)) = 8 / (2 - eta_N(k))
# Check: UV (eta_N = -2) => d_s = 8/(2 - (-2)) = 2.000
#        IR (eta_N =  0) => d_s = 8/(2 - 0)    = 4.000
def d_s(eta):
    return 8.0 / (2.0 - eta)

for name, y0 in trajectories.items():
    print(f"\n--- {name} | start (g0, lam0) = ({y0[0]:.4f}, {y0[1]:.4f}) at t=4.0 ---")
    sol_rg = solve_ivp(rhs, (4.0, -4.0), y0, method='Radau', rtol=1e-10, atol=1e-12,
                       events=[event_pole, event_g_small], max_step=0.05)
    ts_want = [4.0, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0, -4.0]
    t_arr, g_arr, l_arr = sol_rg.t, sol_rg.y[0], sol_rg.y[1]
    print(f"  {'t':>6s} | {'g(t)':>10s} | {'lambda(t)':>10s} | {'eta_N(t)':>10s} | {'d_s(t)':>8s}")
    print("  " + "-" * 56)
    for tw in ts_want:
        if tw >= t_arr[-1]:
            # interpolate since t_arr is descending
            gi = np.interp(tw, t_arr[::-1], g_arr[::-1])
            li = np.interp(tw, t_arr[::-1], l_arr[::-1])
            ei = eta_N(gi, li)
            dsi = d_s(ei)
            print(f"  {tw:6.2f} | {gi:10.6f} | {li:10.6f} | {ei:10.6f} | {dsi:8.4f}")
    if len(sol_rg.t_events[0]) > 0:
        print(f"  [Reached lambda = 0.495 near-pole at t = {sol_rg.t_events[0][0]:.4f}, g = {sol_rg.y_events[0][0][0]:.6f}]")

print("\n" + "=" * 80)
print("2. SYMBOLIC VERIFICATION OF STANDARD MODEL ANOMALY CANCELLATION (SYMPY)")
print("=" * 80)

# One generation of left-handed Weyl fermions: (name, dim_SU3, dim_SU2, Y_hypercharge)
# Convention: Q = T_3 + Y (so Y_Q = 1/6, Y_uc = -2/3, Y_dc = 1/3, Y_L = -1/2, Y_ec = 1)
sm_gen = [
    ("Q_L",   3, 2, sp.Rational(1, 6)),
    ("u_R^c", 3, 1, sp.Rational(-2, 3)),
    ("d_R^c", 3, 1, sp.Rational(1, 3)),
    ("L_L",   1, 2, sp.Rational(-1, 2)),
    ("e_R^c", 1, 1, sp.Rational(1, 1)),
]

# 1. Mixed U(1)_Y - gravitational: sum(d3 * d2 * Y)
A_grav_U1 = sum(d3 * d2 * Y for _, d3, d2, Y in sm_gen)
# 2. SU(3)^2 U(1)_Y: sum_{SU(3) triplets} (d2 * T(3) * Y), T(3) = 1/2
A_SU3_U1 = sum(d2 * sp.Rational(1, 2) * Y for _, d3, d2, Y in sm_gen if d3 == 3)
# 3. SU(2)^2 U(1)_Y: sum_{SU(2) doublets} (d3 * T(2) * Y), T(2) = 1/2
A_SU2_U1 = sum(d3 * sp.Rational(1, 2) * Y for _, d3, d2, Y in sm_gen if d2 == 2)
# 4. U(1)_Y^3: sum(d3 * d2 * Y^3)
A_U1_cubed = sum(d3 * d2 * Y**3 for _, d3, d2, Y in sm_gen)
# 5. SU(3)^3: sum(d2 * A(rep)), A(3) = +1, A(3bar) = -1
A_SU3_cubed = 2 * (+1) + 1 * (-1) + 1 * (-1)
# 6. Witten global SU(2) anomaly: number of Weyl SU(2) doublets
N_doublets = sum(d3 for _, d3, d2, _ in sm_gen if d2 == 2)

print("Convention: Q = T_3 + Y (exact rational arithmetic via SymPy)")
for name, d3, d2, Y in sm_gen:
    print(f"  {name:6s}: ({d3}, {d2}, Y={str(Y):>4s})  mult={d3*d2}  mult*Y={str(d3*d2*Y):>4s}  mult*Y^3={str(d3*d2*Y**3):>8s}")

print(f"\nAnomaly Coefficients (1 generation):")
print(f"  [Grav]^2 U(1)_Y:  sum(Y)          = {A_grav_U1}  (PASS: {A_grav_U1 == 0})")
print(f"  SU(3)^2 U(1)_Y:   sum_3(T(3)*Y)   = {A_SU3_U1}  (sum_3 Y = {2*A_SU3_U1})  (PASS: {A_SU3_U1 == 0})")
print(f"  SU(2)^2 U(1)_Y:   sum_2(T(2)*Y)   = {A_SU2_U1}  (sum_2 Y = {2*A_SU2_U1})  (PASS: {A_SU2_U1 == 0})")
print(f"  U(1)_Y^3:         sum(Y^3)        = {A_U1_cubed}  (PASS: {A_U1_cubed == 0})")
print(f"  SU(3)^3:          sum(A_SU3)      = {A_SU3_cubed}  (PASS: {A_SU3_cubed == 0})")
print(f"  Witten SU(2):     N_doublets      = {N_doublets}  (mod 2 = {N_doublets % 2})  (PASS: {N_doublets % 2 == 0})")

print("\n" + "=" * 80)
print("3. COSMOLOGICAL CONSTANT & PLANCK-STAR TIMESCALE AUDIT (CODATA/PLANCK 2018)")
print("=" * 80)

# Exact CODATA 2018/2022 + Planck 2018 constants
hbar = 1.054571817e-34       # J*s
c = 2.99792458e8             # m/s (exact SI)
G = 6.67430e-11              # m^3 kg^-1 s^-2
Mpc = 3.0856775814913673e22  # m
M_sun = 1.98847e30           # kg
yr = 365.25 * 86400.0        # Julian year in seconds

H0_kms_Mpc = 67.4
H0 = H0_kms_Mpc * 1e3 / Mpc  # s^-1
Omega_Lambda = 0.685

# Planck units
M_Pl = np.sqrt(hbar * c / G)            # standard Planck mass (kg)
M_P_red = M_Pl / np.sqrt(8.0 * np.pi)   # reduced Planck mass (kg)
t_Pl = np.sqrt(hbar * G / c**5)         # Planck time (s)
l_Pl = np.sqrt(hbar * G / c**3)         # Planck length (m)

# Cosmological constant & dark energy density
rho_crit = 3.0 * H0**2 / (8.0 * np.pi * G)  # kg / m^3
rho_Lambda_SI = Omega_Lambda * rho_crit     # kg / m^3
rho_Lambda_energy = rho_Lambda_SI * c**2    # J / m^3
Lambda_obs = 3.0 * Omega_Lambda * (H0 / c)**2  # m^-2

# Dimensionless Lambda_obs * G (in natural units hbar=c=1, G = l_Pl^2)
Lambda_G_dimless = Lambda_obs * l_Pl**2

# rho_Lambda / M_Pl^4 and rho_Lambda / M_P_red^4 (natural units: rho_Pl = c^5/(hbar G^2))
rho_Pl_energy = c**7 / (hbar * G**2)  # J / m^3
rho_over_MPl4 = rho_Lambda_energy / rho_Pl_energy
rho_over_MPred4 = rho_over_MPl4 * (8.0 * np.pi)**2

# Convert rho_Lambda_energy to eV^4 (1 eV = 1.602176634e-19 J, hbar*c = 1.973269804e-7 eV*m)
eV_J = 1.602176634e-19
hbar_c_eVm = (hbar * c) / eV_J
rho_Lambda_eV4 = (rho_Lambda_energy / eV_J) * hbar_c_eVm**3
rho_Lambda_scale_meV = (rho_Lambda_eV4**0.25) * 1e3

print(f"Fundamental Constants:")
print(f"  H_0         = {H0_kms_Mpc:.1f} km/s/Mpc = {H0:.6e} s^-1")
print(f"  Omega_L     = {Omega_Lambda:.3f}")
print(f"  M_Pl        = {M_Pl:.6e} kg  (standard sqrt(hbar*c/G))")
print(f"  M_P (red.)  = {M_P_red:.6e} kg  (reduced M_Pl/sqrt(8*pi))")
print(f"  t_Pl        = {t_Pl:.6e} s")
print(f"  l_Pl        = {l_Pl:.6e} m")

print(f"\nCosmological Constant Audit:")
print(f"  rho_crit       = {rho_crit:.6e} kg/m^3")
print(f"  rho_Lambda     = {rho_Lambda_SI:.6e} kg/m^3 = {rho_Lambda_energy:.6e} J/m^3")
print(f"  rho_Lambda^(1/4) = {rho_Lambda_scale_meV:.4f} meV")
print(f"  Lambda_obs     = {Lambda_obs:.6e} m^-2")
print(f"  Lambda_obs * G (l_Pl^2, hbar=c=1) = {Lambda_G_dimless:.6e}")
print(f"  rho_Lambda / M_Pl^4    = {rho_over_MPl4:.6e}  (log10 = {np.log10(rho_over_MPl4):.2f})")
print(f"  rho_Lambda / M_P_red^4 = {rho_over_MPred4:.6e}  (log10 = {np.log10(rho_over_MPred4):.2f})")

print(f"\nPlanck-Star BH -> WH Tunneling vs. Hawking Evaporation (alpha = 1.0):")
print(f"  tau_BH->WH = alpha * (M/M_Pl)^2 * t_Pl")
print(f"  tau_evap   = 5120 * pi * G^2 * M^3 / (hbar * c^4)")
print(f"  Ratio tau_evap / tau_BH->WH = (5120*pi/alpha) * (M/M_Pl)\n")

t_universe_yr = 13.797e9  # Planck 2018 age of universe (yr)
masses = [
    ("1e15 kg (PBH)", 1e15),
    ("1e23 kg (lunar-ish)", 1e23),
    ("1 M_sun", M_sun),
    ("1e6 M_sun (SMBH)", 1e6 * M_sun),
]

print(f"  {'Mass':20s} | {'M/M_Pl':>11s} | {'tau_BH->WH (s)':>14s} | {'tau_BH->WH (yr)':>15s} | {'tau_evap (s)':>14s} | {'tau_evap (yr)':>15s} | {'ratio':>11s}")
print("  " + "-" * 116)
for label, M in masses:
    m_ratio = M / M_Pl
    tau_bhwh_s = 1.0 * (m_ratio**2) * t_Pl
    tau_bhwh_yr = tau_bhwh_s / yr
    tau_evap_s = 5120.0 * np.pi * G**2 * M**3 / (hbar * c**4)
    tau_evap_yr = tau_evap_s / yr
    ratio = tau_evap_s / tau_bhwh_s
    print(f"  {label:20s} | {m_ratio:11.4e} | {tau_bhwh_s:14.4e} | {tau_bhwh_yr:15.4e} | {tau_evap_s:14.4e} | {tau_evap_yr:15.4e} | {ratio:11.4e}")

# Also compute BH mass with tau_BH->WH = t_universe (alpha=1)
M_today_bhwh = M_Pl * np.sqrt(t_universe_yr * yr / t_Pl)
print(f"\n  Check: M with tau_BH->WH (alpha=1) = t_universe ({t_universe_yr/1e9:.3f} Gyr): {M_today_bhwh:.4e} kg ({M_today_bhwh/M_sun:.4e} M_sun)")
