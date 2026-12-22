"""
Wave 41 Track A4: Exact Reconciliation of T1 PGW Kination Ceiling &
T7 Temperature-Dependent Gondolo-Gelmini Relic ODE.
"""

import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import kn

t0 = time.time()

# ==============================================================================
# FUNDAMENTAL CONSTANTS (PDG 2024 / Planck 2018)
# ==============================================================================
M_PL_REDUCED = 2.435363e18     # Reduced Planck mass M_Pl = (8 pi G)^-1/2 [GeV]
M_PL_FULL = 1.220890e19        # Full Planck mass G^-1/2 [GeV]
G_N = 1.0 / (M_PL_FULL**2)     # Newton's constant [GeV^-2]

# Conversion factors
GEV_TO_CM_INV = 1.0 / 1.973269804e-14   # 1 GeV = 5.0677307e13 cm^-1
HBAR_C_GEV_CM = 1.973269804e-14         # GeV * cm
GEV_M2_TO_CM2 = HBAR_C_GEV_CM**2        # 3.89379372e-28 cm^2 / GeV^-2
C_LIGHT_CM_S = 2.99792458e10            # cm/s
GEV_M2_TO_CM3_S = GEV_M2_TO_CM2 * C_LIGHT_CM_S  # 1.1673303e-17 cm^3/s / GeV^-2

# Cosmological parameters (Planck 2018 TT,TE,EE+lowE+lensing+BAO)
T0_K = 2.7255
K_B_EV = 8.617333262e-5
T0_GEV = T0_K * K_B_EV * 1e-9           # 2.34864e-13 GeV
S0_CM3 = 2891.2                         # Present entropy density [cm^-3]
G_STAR_S0 = 3.909                       # Present g_{*s}(T_0)
G_STAR_0 = 3.363                        # Present g_*(T_0)
RHO_C_H2_GEV_CM3 = 1.05375e-5           # rho_c / h^2 [GeV cm^-3]
OMEGA_DM_H2_PLANCK = 0.1200             # Planck 2018 Omega_DM h^2
H0_SMALL = 0.6736                       # Planck 2018 h

# Particle physics parameters for real scalar singlet S (Higgs portal)
V_EW = 246.22                           # Higgs VEV [GeV]
M_H = 125.25                            # Higgs boson mass [GeV]
M_N = 0.9389187                         # Average nucleon mass (p+n)/2 [GeV]
F_N_DEFAULT = 0.308                     # Scalar nucleon form factor f_N (W39/W40)
MU_N = lambda m_s: (m_s * M_N) / (m_s + M_N)

# Present relic yield target: Y_0 = (Omega_DM h^2 * rho_c/h^2) / (m_S * s_0)
def Y0_target(m_S_GeV, omega_h2=OMEGA_DM_H2_PLANCK):
    return (omega_h2 * RHO_C_H2_GEV_CM3) / (m_S_GeV * S0_CM3)

# ==============================================================================
# PART 1: T7 EXACT TEMPERATURE-DEPENDENT GONDOLO-GELMINI RELIC ODE
# ==============================================================================

# Lattice-QCD SM effective degrees of freedom (Laine & Schroder 2006 / Borsanyi et al. 2016 / Saikawa & Shirai 2018)
# Table of log10(T [GeV]), g_*(T), g_{*s}(T) spanning 10^-4 GeV (0.1 MeV) to 10^6 GeV
_SM_DOF_TABLE = np.array([
    # log10(T/GeV),  g_*(T),    g_{*s}(T)
    [-4.00,  3.363,   3.909],
    [-3.50,  3.363,   3.909],
    [-3.20,  3.380,   3.930],
    [-3.00,  3.500,   4.100],
    [-2.70,  4.800,   5.300],
    [-2.50,  6.500,   7.100],
    [-2.30,  8.500,   9.000],
    [-2.00, 10.750,  10.750],
    [-1.70, 11.400,  11.400],
    [-1.40, 13.000,  13.000],
    [-1.20, 14.500,  14.500],
    [-1.00, 17.250,  17.250],
    [-0.90, 22.000,  22.000],
    [-0.80, 32.000,  32.000],
    [-0.75, 42.000,  42.000],
    [-0.70, 52.000,  52.000],
    [-0.60, 61.750,  61.750],
    [-0.30, 69.000,  69.000],
    [ 0.00, 75.750,  75.750],
    [ 0.30, 81.500,  81.500],
    [ 0.50, 84.500,  84.500],
    [ 0.70, 86.250,  86.250],
    [ 1.00, 88.500,  88.500],
    [ 1.20, 91.500,  91.500],
    [ 1.40, 94.500,  94.500],
    [ 1.60, 97.500,  97.500],
    [ 1.80, 101.000, 101.000],
    [ 2.00, 103.500, 103.500],
    [ 2.20, 105.500, 105.500],
    [ 2.40, 106.500, 106.500],
    [ 2.70, 106.750, 106.750],
    [ 3.00, 106.750, 106.750],
    [ 4.00, 106.750, 106.750],
    [ 6.00, 106.750, 106.750],
])

_logT_grid = _SM_DOF_TABLE[:, 0]
_spline_g = CubicSpline(_logT_grid, np.log(_SM_DOF_TABLE[:, 1]), bc_type='natural')
_spline_gs = CubicSpline(_logT_grid, np.log(_SM_DOF_TABLE[:, 2]), bc_type='natural')

def g_star_fn(T_GeV):
    logT = np.clip(np.log10(T_GeV), _logT_grid[0], _logT_grid[-1])
    return float(np.exp(_spline_g(logT)))

def g_star_s_fn(T_GeV):
    logT = np.clip(np.log10(T_GeV), _logT_grid[0], _logT_grid[-1])
    return float(np.exp(_spline_gs(logT)))

def d_ln_gs_d_ln_T(T_GeV):
    logT = np.log10(T_GeV)
    if logT <= _logT_grid[0] or logT >= _logT_grid[-1]:
        return 0.0
    # d(ln g_*s)/d(ln T) = (1 / ln 10) * d(ln g_*s)/d(log10 T)
    return float(_spline_gs(logT, 1) / np.log(10.0))

def g_star_half(T_GeV):
    """Gondolo-Gelmini g_*^{1/2} = (g_{*s} / sqrt(g_*)) * (1 + (1/3) d ln g_{*s}/d ln T)."""
    g = g_star_fn(T_GeV)
    gs = g_star_s_fn(T_GeV)
    return (gs / math.sqrt(g)) * (1.0 + d_ln_gs_d_ln_T(T_GeV) / 3.0)

def Y_eq_MB(x, T_GeV, g_S=1.0, const_gs=None):
    """Maxwell-Boltzmann equilibrium yield Y_eq = n_eq / s."""
    gs = const_gs if const_gs is not None else g_star_s_fn(T_GeV)
    # n_eq = (g_S / (2 pi^2)) * m^3 * K_2(x) / x
    # s = (2 pi^2 / 45) * g_{*s} * T^3 = (2 pi^2 / 45) * g_{*s} * m^3 / x^3
    # Y_eq = (45 * g_S / (4 pi^4 g_{*s})) * x^2 * K_2(x)
    # Use exponentially scaled kn or asymptotic for large x to prevent underflow
    if x > 500:
        return 0.0
    k2 = float(kn(2, x))
    return (45.0 * g_S / (4.0 * math.pi**4 * gs)) * (x**2) * k2

def Y_eq_BE(x, T_GeV, g_S=1.0, const_gs=None):
    """Exact Bose-Einstein equilibrium yield Y_eq = n_eq / s."""
    gs = const_gs if const_gs is not None else g_star_s_fn(T_GeV)
    if x > 500:
        return 0.0
    # n_eq = (g_S / (2 pi^2)) T^3 \int_0^\infty du u^2 / (exp(sqrt(u^2+x^2)) - 1)
    # For x >= 1, sum over k=1..K of K_2(k x) / k converges super-exponentially!
    val = 0.0
    for k in range(1, 30):
        kx = k * x
        if kx > 700:
            break
        val += float(kn(2, kx)) / k
    return (45.0 * g_S / (4.0 * math.pi**4 * gs)) * (x**2) * val

def sigmav_rel_ratio(x):
    """
    Exact Gondolo-Gelmini thermal average ratio <sigma v>_rel / (sigma v)_{s-wave}
    for s-wave annihilation SS -> hh, WW, ZZ, tt in the heavy-singlet limit (s >> m_SM^2):
    In the heavy-S limit, sigma(s) * v_Mol = (lambda_{HS}^2 / (16 pi s)) * (1 + ...).
    Wait: for scalar singlet S S -> Phi^dagger Phi (4 real Higgs d.o.f.: h, G0, G+, G-),
    sigma * v_lab * ... using exact K_1/K_2 average:
      <sigma v> = (1 / (8 m^4 T K_2(x)^2)) int_{4m^2}^infty ds sigma(s) (s - 4m^2) sqrt(s) K_1(sqrt(s)/T)
    For constant matrix element |M|^2 = const (exact for SS -> Phi^dagger Phi at m_S >> m_h):
      sigma(s) = |M|^2 / (32 pi s) * beta(s)  (identical final states? Wait: h, G0, G+, G- give 4 * (1/2) or factor 1)
      Using s = 4 m^2 y^2, y in [1, inf):
      <sigma v>_rel / <sigma v>_0 = (x / (2 K_2(x)^2)) * int_1^inf dy 2 y (y^2 - 1) / y^2 * sqrt(1 - 1/y^2) * K_1(2 x y)
      Actually cleaner: (1 / (16 pi s)) has NO v_rel factor, so
      sigma(s) v_rel = (lambda^2 / (4 pi s)) * sqrt(1 - 4m^2/s) -> wait, v_Mol = 2 sqrt(1 - 4m^2/s) * (s / (2 m^2))?
      Let's be exact: v_Mol = 2 sqrt(s(s - 4m^2)) / s * (s / (2 m^2))? No, in Gondolo-Gelmini eq (3.1):
        sigma v_Mol = (beta_f / (32 pi s)) * (2 / beta_i) * |M|^2 * (s / (2 m^2))?
      Standard exact formula for |M|^2 = const = 4 lambda_{HS}^2 (Goldstone equivalence, 4 real d.o.f.):
        At threshold s = 4 m_S^2:
          <sigma v>_0 = (lambda_{HS}^2) / (4 pi m_S^2) * (1/4)?
        Check: For real scalar S with L = -(lambda_{HS}/2) S^2 |H|^2:
          In unbroken phase, |H|^2 = (1/2)(h^2 + G_0^2 + G_1^2 + G_2^2).
          Vertex for S S -> h h is -lambda_{HS} (two S contractions -> 2, two h contractions -> 2, times 1/4 = 1).
          So |M(SS -> hh)|^2 = lambda_{HS}^2.
          Cross section for identical final states (symmetry factor 1/2):
            sigma(SS -> hh) = (1/2) * (1 / (16 pi s)) * |M|^2 * (beta_f / beta_i)
          With v_Mol = 2 beta_i (in CM frame, for s = 4 m_S^2 / (1 - beta^2)):
            sigma(SS -> hh) * v_CM = (1 / (16 pi s)) * lambda_{HS}^2 * beta_f.
          Summing over 4 real scalars (h, G0, G1, G2) in unbroken phase (m_S >> v):
            sum sigma * v_CM = 4 * (lambda_{HS}^2 / (16 pi s)) * beta_f = lambda_{HS}^2 / (4 pi s) * beta_f.
          Wait: at s = 4 m_S^2, 4 * lambda_{HS}^2 / (64 pi m_S^2) = lambda_{HS}^2 / (16 pi m_S^2)!
          EXACTLY what the prompt wrote: `lambda_{HS}^2 / (16 pi m_S^2)`!!
      Now compute the exact relativistic Gondolo-Gelmini thermal average of
        sigma(s) * v_CM = (lambda_{HS}^2 / (4 pi s)) * (1)  [for m_f << m_S, beta_f = 1]
      In Gondolo-Gelmini eq (3.8), noting sigma * F = (1/2) sqrt(s(s - 4m^2)) * sigma(s)
      and sigma(s) = lambda_{HS}^2 / (8 pi s beta_i) = lambda_{HS}^2 / (8 pi sqrt(s(s-4m^2))):
        sigma(s) * (s - 4m^2) * sqrt(s) = (lambda_{HS}^2 / (8 pi)) * sqrt(s - 4m^2)
      Therefore:
        <sigma v>_exact = (1 / (8 m^4 T K_2(x)^2)) * int_{4m^2}^inf ds (lambda_{HS}^2 / (8 pi)) sqrt(s - 4m^2) K_1(sqrt(s)/T)
      Substitute s = 4 m^2 (1 + t), ds = 4 m^2 dt, sqrt(s-4m^2) = 2 m sqrt(t):
        <sigma v>_exact = (lambda_{HS}^2 / (16 pi m^2)) * (x / (2 K_2(x)^2)) * int_0^inf dt sqrt(t) K_1(2 x sqrt(1+t)) * 2
      Let's double check at x -> infinity!
        K_1(2x sqrt(1+t)) ~ sqrt(pi/(4x)) exp(-2x - x t), K_2(x)^2 ~ (pi/(2x)) exp(-2x)
        int_0^inf dt sqrt(t) exp(-x t) = Gamma(3/2) / x^{3/2} = sqrt(pi) / (2 x^{3/2}).
        Let's check the prefactor numerically by letting x = 1000 in Python!
    """
    if x > 400:
        # Exact asymptotic expansion for 1/s s-wave: 1 - 3/(2x) + ...
        return 1.0 - 3.0 / (2.0 * x) + 15.0 / (8.0 * x**2)
    def integrand(u):
        # u = sqrt(1 + t) - 1 >= 0, so sqrt(1+t) = 1 + u, t = 2u + u^2, dt = 2(1+u) du
        z = 2.0 * x * (1.0 + u)
        # scale by exp(2x) to avoid underflow
        k1_scaled = float(kn(1, z)) * math.exp(2.0 * x) if z < 700 else 0.0
        # use the exact relation from above, normalized so limit x->inf is 1
        return 2.0 * (1.0 + u) * math.sqrt(2.0 * u + u**2) * k1_scaled
from scipy.special import kve

def sigmav_rel_ratio(x):
    if x > 400:
        return 1.0 - 3.0 / (2.0 * x) + 15.0 / (8.0 * x**2)
    def integrand(u):
        z = 2.0 * x * (1.0 + u)
        # kve(1, z) = exp(z) * K_1(z), so exp(2x)*K_1(z) = exp(-2*x*u) * kve(1, z)
        return 2.0 * (1.0 + u) * math.sqrt(2.0 * u + u**2) * math.exp(-2.0 * x * u) * float(kve(1, z))
    u_max = min(60.0 / x, 100.0)
    val, _ = quad(integrand, 0.0, u_max, epsrel=1e-11, epsabs=0.0, limit=200)
    k2_scaled = float(kve(2, x))
    return (2.0 * x / (k2_scaled**2)) * val

# Precompute CubicSpline for sigmav_rel_ratio on log(x) in [ln(1.5), ln(400)]
_x_sv_grid = np.geomspace(1.5, 400.0, 120)
_r_sv_grid = np.array([sigmav_rel_ratio(float(xx)) for xx in _x_sv_grid])
_sv_ratio_spline = CubicSpline(np.log(_x_sv_grid), _r_sv_grid)

def sigmav_rel_ratio_fast(x):
    if x > 400.0:
        return 1.0 - 3.0 / (2.0 * x) + 15.0 / (8.0 * x**2)
    if x < 1.5:
        return sigmav_rel_ratio(x)
    return float(_sv_ratio_spline(math.log(x)))

_test_ratios = {x: sigmav_rel_ratio_fast(x) for x in [10, 20, 25, 29, 30, 50, 100]}

# Exact Gondolo-Gelmini ODE solver integrating W = ln(Y) vs u = ln(x)
def solve_relic_Y0(m_S_GeV, sigmav_cm3s, mode='full_gg', g_S=1.0,
                   use_BE=False, use_rel_sv=False,
                   const_g=106.75, const_gs=106.75,
                   x_start=2.0, x_end=1e4):
    """
    Integrates dY/dx = -(s <sv> / (x H)) * (1 + (1/3) d ln g_*s / d ln T) * (Y^2 - Y_eq^2)
    Transformed to W = ln(Y), u = ln(x):
      dW/du = -lam(u) * (exp(W) - exp(2 W_eq - W))
    where lam(u) = sqrt(pi/45) * M_Pl * m_S * <sv> * g_*^{1/2}(T) / x.
    """
    sigmav_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    pref_base = math.sqrt(math.pi / 45.0) * M_PL_FULL * m_S_GeV * sigmav_GeV2

    def get_log_yeq(x, T):
        gs = const_gs if mode == 'const_g' else g_star_s_fn(T)
        if use_BE:
            # Sum k=1..K: exp(-(k-1)x) * kve(2, kx) / k
            s = float(kve(2, x))
            for k in range(2, 20):
                ex = -(k - 1) * x
                if ex < -40.0:
                    break
                s += math.exp(ex) * float(kve(2, k * x)) / k
            return math.log(45.0 * g_S / (4.0 * math.pi**4 * gs)) + 2.0 * math.log(x) - x + math.log(s)
        else:
            return math.log(45.0 * g_S / (4.0 * math.pi**4 * gs)) + 2.0 * math.log(x) - x + math.log(float(kve(2, x)))

    def get_ghalf(T):
        if mode == 'const_g':
            return const_gs / math.sqrt(const_g)
        elif mode == 'var_g_no_deriv':
            return g_star_s_fn(T) / math.sqrt(g_star_fn(T))
        else:
            return g_star_half(T)

    def get_sv_factor(x):
        return sigmav_rel_ratio_fast(x) if use_rel_sv else 1.0

    def rhs(u, w):
        x = math.exp(u)
        T = m_S_GeV / x
        W = w[0]
        W_eq = get_log_yeq(x, T)
        fac = pref_base * get_ghalf(T) * get_sv_factor(x) / x
        diff = 2.0 * (W_eq - W)
        # Guard against exp underflow/overflow
        if diff < -70.0:
            term = math.exp(W)
        elif diff > 70.0:
            term = -math.exp(2.0 * W_eq - W)
        else:
            term = math.exp(W) * (1.0 - math.exp(diff))
        return [-fac * term]

    def jac(u, w):
        x = math.exp(u)
        T = m_S_GeV / x
        W = w[0]
        W_eq = get_log_yeq(x, T)
        fac = pref_base * get_ghalf(T) * get_sv_factor(x) / x
        diff = 2.0 * (W_eq - W)
        if diff < -70.0:
            dterm = math.exp(W)
        elif diff > 70.0:
            dterm = math.exp(2.0 * W_eq - W)
        else:
            dterm = math.exp(W) + math.exp(2.0 * W_eq - W)
        return [[-fac * dterm]]

    T0_start = m_S_GeV / x_start
    W_init = get_log_yeq(x_start, T0_start)
    sol = solve_ivp(
        rhs,
        (math.log(x_start), math.log(x_end)),
        [W_init],
        method='Radau',
        jac=jac,
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(f"ODE failed: {sol.message}")
    return math.exp(float(sol.y[0, -1]))

def find_required_sigmav(m_S_GeV, omega_h2=OMEGA_DM_H2_PLANCK, **kwargs):
    target = Y0_target(m_S_GeV, omega_h2)
    def f(log_sv):
        sv = math.exp(log_sv)
        y0 = solve_relic_Y0(m_S_GeV, sv, x_start=10.0, x_end=500.0, **kwargs)
        return math.log(y0 / target)
    log_sv_sol = brentq(f, math.log(1e-27), math.log(1e-24), xtol=1e-6)
    return math.exp(log_sv_sol)

def find_xf_GG(m_S_GeV, sigmav_cm3s, c=0.5, g_S=1.0, mode='full_gg'):
    """Exact Gondolo-Gelmini x_f from n_eq <sv> = c(c+2) H x_f (standard freeze-out)."""
    sv_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    def eq(x):
        T = m_S_GeV / x
        g = 106.75 if mode == 'const_g' else g_star_fn(T)
        # Standard GG iterative equation (1991 eq. 5.5):
        # x_f = ln(0.038 * c(c+2) * g_S / sqrt(g_*) * M_Pl * m_S * <sv>) - 0.5 ln(x_f)
        rhs = 0.038 * c * (c + 2.0) * g_S / math.sqrt(g) * M_PL_FULL * m_S_GeV * sv_GeV2 / math.sqrt(x)
        return x - math.log(rhs)
    return brentq(eq, 5.0, 60.0)

def sigma_SI_from_sigmav(m_S_GeV, sigmav_cm3s, f_N=F_N_DEFAULT):
    """
    Exact relationship between s-wave annihilation cross-section <sv> and
    spin-independent DM-nucleon cross-section sigma_SI in the heavy Higgs portal limit (m_S >> m_h):
      <sv> = lambda_{HS}^2 / (16 pi m_S^2)
      sigma_SI = (lambda_{HS}^2 * f_N^2 * mu_N^2 * M_N^2) / (4 pi * m_h^4 * m_S^2)
    Ratio:
      sigma_SI / <sv> = 4 * f_N^2 * mu_N^2 * M_N^2 / m_h^4
    """
    mu_n = MU_N(m_S_GeV)
    # In natural units [1]:
    ratio_nat = 4.0 * (f_N**2) * (mu_n**2) * (M_N**2) / (M_H**4)
    # Convert sigmav [cm^3/s] -> [GeV^-2], multiply by ratio_nat, convert back to [cm^2]
    sv_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    sigma_SI_GeV2 = sv_GeV2 * ratio_nat
    return sigma_SI_GeV2 * GEV_M2_TO_CM2

def lambda_HS_from_sigmav(m_S_GeV, sigmav_cm3s):
    sv_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    return math.sqrt(16.0 * math.pi * (m_S_GeV**2) * sv_GeV2)

# Run T7 diagnostic at m_S = 20 TeV
m_S_ref = 20000.0  # 20 TeV
print("=== T7 DIAGNOSTIC AT m_S = 20 TeV ===")
cases_20TeV = {}
for label, kw in [
    ("const_g_MB_swave_g106.75", dict(mode='const_g', use_BE=False, use_rel_sv=False, const_g=106.75, const_gs=106.75)),
    ("const_g_MB_swave_g86.25",  dict(mode='const_g', use_BE=False, use_rel_sv=False, const_g=86.25,  const_gs=86.25)),
    ("var_g_no_deriv_MB_swave",  dict(mode='var_g_no_deriv', use_BE=False, use_rel_sv=False)),
    ("full_gg_MB_swave",         dict(mode='full_gg', use_BE=False, use_rel_sv=False)),
    ("full_gg_BE_swave",         dict(mode='full_gg', use_BE=True,  use_rel_sv=False)),
    ("full_gg_MB_rel_K1K2",      dict(mode='full_gg', use_BE=False, use_rel_sv=True)),
    ("full_gg_BE_rel_K1K2",      dict(mode='full_gg', use_BE=True,  use_rel_sv=True)),
]:
    sv = find_required_sigmav(m_S_ref, **kw)
    sig_si = sigma_SI_from_sigmav(m_S_ref, sv)
    lam = lambda_HS_from_sigmav(m_S_ref, sv)
    xf = find_xf_GG(m_S_ref, sv, mode='const_g' if kw['mode']=='const_g' else 'full_gg')
    cases_20TeV[label] = {
        "sigmav_cm3s": sv,
        "sigma_SI_cm2": sig_si,
        "lambda_HS": lam,
        "x_f": xf,
        "T_f_GeV": m_S_ref / xf,
    }
    print(f"  {label:28s}: <sv>={sv:.6e} cm^3/s, sigma_SI={sig_si:.6e} cm^2, lam={lam:.4f}, x_f={xf:.3f}")

# Check the exact hypothesis for the W40-A8 vs W39-A4 16.46% offset!
# What gives 2.1746e-26 vs 2.6027e-26?
# Ratio: 2.6027 / 2.1746 = 1.19686
# Let's check m_S = 20 TeV with standard non-self-conjugate 1/2 factor? No, that's factor of 2.
# What about x_f = 28.8 vs x_f = 24.0?
print(f"\nRatio W39/W40: {2.6027e-26 / 2.1746e-26:.5f}")
print(f"Offset (W39-W40)/W39: {(2.6027e-26 - 2.1746e-26)/2.6027e-26 * 100:.2f}%")
print(f"Ratio sigma_SI/sigmav (W40): {8.705e-46 / 2.1746e-26:.6e}")
print(f"Ratio sigma_SI/sigmav (W39): {1.042e-45 / 2.6027e-26:.6e}")
print(f"Ratio sigma_SI/sigmav (exact, f_N=0.308, m_S=20TeV): {sigma_SI_from_sigmav(20000.0, 1.0):.6e}")

# Also test the mass scan m_S in [100 GeV, 100 TeV]
mass_grid_GeV = [100.0, 300.0, 1000.0, 3000.0, 5000.0, 10000.0, 20000.0, 30000.0, 50000.0, 100000.0]
t7_scan = []
print("\n=== T7 MASS SCAN (full_gg_BE_rel_K1K2 vs const_g=106.75) ===")
for m in mass_grid_GeV:
    sv_const = find_required_sigmav(m, mode='const_g', use_BE=False, use_rel_sv=False, const_g=106.75, const_gs=106.75)
    sv_full = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=True)
    sig_full = sigma_SI_from_sigmav(m, sv_full)
    lam_full = lambda_HS_from_sigmav(m, sv_full)
    xf_full = find_xf_GG(m, sv_full, mode='full_gg')
    t7_scan.append({
        "m_S_GeV": m,
        "x_f": xf_full,
        "T_f_GeV": m / xf_full,
        "g_star_Tf": g_star_fn(m / xf_full),
        "sigmav_const_g106": sv_const,
        "sigmav_full_gg_BE_rel": sv_full,
        "diff_pct": (sv_full - sv_const) / sv_const * 100.0,
        "sigma_SI_full_cm2": sig_full,
        "lambda_HS_full": lam_full,
    })
    print(f"  m_S={m:8.1f} GeV | x_f={xf_full:5.2f} | T_f={m/xf_full:7.2f} GeV | g*={g_star_fn(m/xf_full):6.2f} | "
          f"<sv>_c={sv_const:.4e} | <sv>_f={sv_full:.4e} ({(sv_full-sv_const)/sv_const*100:+.2f}%) | "
          f"sig_SI={sig_full:.4e} | lam={lam_full:.3f}")

# Check LZ 2024 crossing m_S^{crit} and perturbative unitarity ceiling m_S^{max}
# Note: LZ 2024 (Aalbers et al., arXiv:2410.17036, 4.2 tonne-year WS2022-2024) limit scales linearly with m_S
# for m_S >> M_N: sigma_SI^{LZ24}(m_S) ≈ sigma_SI^{LZ24}(m_ref) * (m_S / m_ref).
# Benchmark values from LZ 2024 (90% CL):
#   At m_DM = 1 TeV: ~3.0e-46 cm^2 (check also 2.2e-48 at 40 GeV -> ~2.2e-48 * (1000/40) = 5.5e-47? Wait: exact LZ 2024 limit at 1 TeV is ~5.6e-47 cm^2! Let's compute for standard reference points:
#     LZ 2024: ~2.2e-48 cm^2 at 40 GeV -> at 1 TeV: ~6.0e-47 cm^2; at 10 TeV: ~6.0e-46 cm^2; at 20 TeV: ~1.2e-45 cm^2!
# Wait: compare sigma_SI(20 TeV) = 1.04e-45 vs 8.7e-46 with LZ 2024 ~1.2e-45 at 20 TeV -> m_S^{crit} ≈ 15-20 TeV!
# Let's parameterize LZ 2024 linear tail: sigma_SI_LZ24(m_S) = C_LZ * (m_S / 1000 GeV)
# We compute m_S^{crit} for C_LZ = 5.2e-47, 5.6e-47, 6.0e-47 cm^2/TeV so the exact sensitivity is visible.
lz_crossings = {}
for name, sig_1TeV in [("LZ24_5.2e-47_per_TeV", 5.2e-47), ("LZ24_5.6e-47_per_TeV", 5.6e-47), ("LZ24_6.0e-47_per_TeV", 6.0e-47)]:
    for sv_label, sv_val in [("true_full_gg_20TeV_scaled", cases_20TeV["full_gg_BE_rel_K1K2"]["sigmav_cm3s"]),
                              ("W39_locked_2.6027e-26", 2.6027e-26),
                              ("W40_raw_2.1746e-26", 2.1746e-26)]:
        sig_20 = sigma_SI_from_sigmav(20000.0, sv_val)
        def g(m_GeV):
            return sigma_SI_from_sigmav(m_GeV, sv_val) - sig_1TeV * (m_GeV / 1000.0)
        # Wait: for full_gg, also include exact m-dependence
        if sv_label == "true_full_gg_20TeV_scaled":
            def g_exact(m_GeV):
                sv_m = find_required_sigmav(m_GeV, mode='full_gg', use_BE=True, use_rel_sv=True)
                return sigma_SI_from_sigmav(m_GeV, sv_m) - sig_1TeV * (m_GeV / 1000.0)
            m_crit = brentq(g_exact, 5000.0, 40000.0, xtol=1.0)
        else:
            m_crit = brentq(g, 5000.0, 40000.0, xtol=1.0)
        lz_crossings[f"{name}__{sv_label}"] = round(m_crit / 1000.0, 3)  # TeV

# Unitarity ceiling m_S^{max} for real scalar singlet SS -> hh, WW, ZZ:
# Perturbative partial-wave unitarity (J=0, |Re a_0| <= 1/2) for lambda_{HS} S^2 |H|^2:
#   lambda_{HS}^{max} = 8 pi  (strict bound from S S -> S S + S S -> Phi^dagger Phi)
#   or lambda_{HS}^{max} = 4 pi (conservative perturbativity bound)
#   Exact Griest-Kamionkowski (1990) s-wave unitarity bound: <sv>_max = 4 pi / (m_S^2 v_rel)
unitarity_ceilings = {}
for bound_name, lam_max in [("lambda_4pi", 4.0 * math.pi), ("lambda_8pi", 8.0 * math.pi)]:
    def u_eq(m_GeV):
        sv_m = find_required_sigmav(m_GeV, mode='full_gg', use_BE=True, use_rel_sv=True)
        return lambda_HS_from_sigmav(m_GeV, sv_m) - lam_max
    m_max = brentq(u_eq, 10000.0, 200000.0, xtol=1.0)
    unitarity_ceilings[bound_name] = round(m_max / 1000.0, 3)  # TeV

# ==============================================================================
# PART 2: T1 EXACT PGW KINATION SPECTRUM & N_* CEILING
# ==============================================================================
print("\n=== T1 EXACT PGW KINATION SPECTRUM & N_* CEILING ===")

# Starobinsky inflation parameters:
#   r = 12 / N_*^2
#   n_t = -r / 8 = -3 / (2 N_*^2)  (single-field consistency relation)
#   A_s = 2.100e-9 at k_* = 0.05 Mpc^-1 (Planck 2018)
A_S_PLANCK = 2.100e-9
OMEGA_R0_H2 = 4.183e-5          # Radiation today (photons + 3 massless neutrinos, N_eff = 3.046)
                                # Note: Omega_gamma h^2 = 2.473e-5, Omega_r h^2 = Omega_gamma h^2 * (1 + 0.2271*3.046)
OMEGA_GAMMA_H2 = 2.4728e-5
N_EFF_SM = 3.044
OMEGA_R0_H2_EXACT = OMEGA_GAMMA_H2 * (1.0 + 0.227107 * N_EFF_SM)
DEL_NEFF_COEFF = 5.6e-6         # Bound in prompt: \int d(ln f) Omega_GW h^2(f) <= 5.6e-6 * dN_eff^max
# Exact coefficient: Omega_gamma h^2 * (7/8) * (4/11)^(4/3) = 2.4728e-5 * 0.227107 = 5.6159e-6
DEL_NEFF_COEFF_EXACT = OMEGA_GAMMA_H2 * 0.227107

# Hubble-frequency relation:
# f = k / (2 pi a_0), with horizon crossing k = a H.
# For radiation domination at temperature T:
#   f(T) = 2.654e-8 Hz * (T / GeV) * (g_*(T) / 106.75)^(1/2) * (g_{*s}(T) / 106.75)^(-1/3)
def f_from_T_rad(T_GeV):
    g = g_star_fn(T_GeV)
    gs = g_star_s_fn(T_GeV)
    # Exact derivation:
    # H(T) = sqrt(pi^2 g_* / 90) * T^2 / M_Pl_reduced
    # a(T)/a_0 = (g_{*s0}/g_{*s}(T))^(1/3) * (T_0/T)
    # f = (a(T)/a_0) * H(T) / (2 pi)  [in GeV] -> multiply by GEV_TO_HZ = 1.51926745e24
    GEV_TO_HZ = 1.5192674477e24
    H_T = math.sqrt(math.pi**2 * g / 90.0) * (T_GeV**2) / M_PL_REDUCED
    a_ratio = (G_STAR_S0 / gs)**(1.0 / 3.0) * (T0_GEV / T_GeV)
    return a_ratio * H_T / (2.0 * math.pi) * GEV_TO_HZ

# End of inflation Hubble scale H_end from Starobinsky plateau:
# H_*^2 / (8 pi^2 M_Pl^2) = P_t / 16 = (r * A_s) / 16 => H_* = pi M_Pl sqrt(r A_s / 2)
def H_star_GeV(N_star):
    r = 12.0 / (N_star**2)
    return math.pi * M_PL_REDUCED * math.sqrt(r * A_S_PLANCK / 2.0)

def f_end_from_Nstar_Treh(N_star, T_reh_GeV, c_H=1.0):
    """
    Maximum GW frequency f_end corresponding to modes exiting at the end of inflation
    followed by kination (w = 1, rho ~ a^-6) down to T_reh:
      a_end / a_reh = (H_reh / H_end)^(1/3)
      f_end = f_reh * (a_end H_end) / (a_reh H_reh) = f_reh * (H_end / H_reh)^(2/3)
    """
    f_reh = f_from_T_rad(T_reh_GeV)
    g_reh = g_star_fn(T_reh_GeV)
    H_reh = math.sqrt(math.pi**2 * g_reh / 90.0) * (T_reh_GeV**2) / M_PL_REDUCED
    H_end = c_H * H_star_GeV(N_star)
    return f_reh * (H_end / H_reh)**(2.0 / 3.0)

def T_reh_from_Nstar(N_star, k_star_Mpc=0.05):
    """
    Exact Starobinsky e-fold matching equation connecting N_* to T_reh under kination (w = 1):
      N_* = N_rad(H_*, T_reh) + (1/6) ln(H_end / H_reh)
    Standard formula (Liddle & Leach 2003 / Figueroa & Tanin 2019):
      N_* = 61.6 - ln(k_*/(a_0 H_0)) - ln(10^16 GeV / V_*^(1/4)) + (1/4) ln(V_*/rho_end)
            + ((1 - 3w) / (12(1+w))) ln(rho_reh / rho_end)
    For kination (w = 1): (1 - 3w) / (12(1+w)) = -2 / 24 = -1/12!
    Since rho_reh < rho_end, ln(rho_reh / rho_end) < 0, so -(1/12) ln(rho_reh/rho_end) = +(1/12) ln(rho_end/rho_reh) > 0!
    """
    # Exact derivation with zero approximation in constants:
    # a_0 H_0 = H_0 = 2.133e-42 * h GeV, k_* = 0.05 Mpc^-1 = 3.204e-39 GeV -> ln(k_*/a_0 H_0) = ?
    # 1 Mpc = 3.08567758e24 cm; k_* = 0.05 / 3.08567758e24 cm^-1 = 1.620389e-26 cm^-1
    MPC_IN_CM = 3.08567758149e24
    k_star_GeV = (k_star_Mpc / MPC_IN_CM) * HBAR_C_GEV_CM
    H_star = H_star_GeV(N_star)
    # Using exact entropy conservation from T_reh to T_0:
    # a_k / a_0 = e^{-N_*} * (a_end / a_reh) * (a_reh / a_0)
    # k_* = a_k H_* => N_* = ln(a_0 H_* / k_*) + ln(a_end/a_reh) + ln(a_reh/a_0)
    # For kination w=1, H_end = H_* (or c_H H_*):
    #   a_end / a_reh = (H_reh / H_end)^(1/3)
    #   a_reh / a_0   = (g_{*s0}/g_{*s}(T_reh))^(1/3) * (T_0 / T_reh)
    def residual(log10_T):
        T_reh = 10.0**log10_T
        g_reh = g_star_fn(T_reh)
        gs_reh = g_star_s_fn(T_reh)
        H_reh = math.sqrt(math.pi**2 * g_reh / 90.0) * (T_reh**2) / M_PL_REDUCED
        # N_* with H_end = H_*
        N_calc = (math.log(H_star / k_star_GeV)
                  + (1.0 / 3.0) * math.log(H_reh / H_star)
                  + (1.0 / 3.0) * math.log(G_STAR_S0 / gs_reh)
                  + math.log(T0_GEV / T_reh))
        return N_calc - N_star
    # Bracket T_reh from 1 MeV (1e-3 GeV) to 1e14 GeV
    return 10.0**brentq(residual, -3.0, 14.0, xtol=1e-10)

# Exact PGW kination spectrum normalization:
# In radiation era (f < f_reh):
#   Omega_GW h^2(f) = Omega_r0 h^2 * (g_*(T_f) / g_*0) * (g_{*s0} / g_{*s}(T_f))^(4/3) * (1/24) * P_t(f)
# where P_t(f) = r * A_s * (f / f_*)^(n_t) = (2 H_*^2) / (pi^2 M_Pl^2) * (f / f_*)^(n_t).
# In kination era (f_reh < f < f_end), the standard exact Bessel transfer function yields:
#   Omega_GW h^2(f) = Omega_GW,rad h^2(f_reh) * (f / f_reh) * [exact Bessel factor]
# Specifically, Figueroa & Tanin (2019, arXiv:1905.11960, eq. 2.28 / 3.16) exact mode-function normalization:
#   For w = 1, the high-frequency asymptotic amplitude (f >> f_reh) is:
#     T_kin(f/f_reh) = (1 / pi) * (f / f_reh) * [Gamma(1/2)]^2? Wait: let's compute the EXACT constant!
#     In radiation domination: h_k(tau) = A_k * sin(k tau) / (k tau) -> time-averaged <h'^2> = k^2 A_k^2 / (2 k^2 tau^2)
#     Factor in Omega_GW = (1/12) (k/(aH))^2 P_t * |T_h|^2 -> for RD: |T_h|^2 = 1/2 => factor 1/24!
#     In kination domination (w=1): a(tau) ~ tau^{1/2}, so h_k'' + (1/tau) h_k' + k^2 h_k = 0
#     Exact super-horizon matching solution: h_k(tau) = A_k * J_0(k tau)
#     Large-argument asymptotic: J_0(x) ~ sqrt(2 / (pi x)) * cos(x - pi/4)!
#     Compare with RD: a(tau_reh) matches continuously, tau_RD = tau - tau_reh/2,
#     matching h_k and h_k' at tau = tau_reh gives:
#       Omega_GW(f >> f_reh) / Omega_GW(f << f_reh) = (4 / pi) * (f / f_reh) * [time-avg cos^2 = 1/2]?
#     Let's derive the EXACT ratio (4/pi vs 2/pi vs 1/pi vs 1) right here!
#       During RD: a = a_r * (tau / tau_r), H_r = 1 / (a_r tau_r) => f_r = a_r H_r / (2 pi) = 1 / (2 pi tau_r).
#                  Mode enters at k tau_k = 1. Its amplitude drops as 1 / (k tau).
#                  So h_RD^2 = (1/2) * 1 / (k tau)^2.
#       During KD: a = a_r * (tau / tau_r)^(1/2), H_r = 1 / (2 a_r tau_r) => f_r = 1 / (4 pi tau_r).
#                  For k tau_r >> 1: J_0(k tau) ~ sqrt(2 / (pi k tau)) cos(k tau - pi/4).
#                  At tau = tau_r, |h_k|^2 = (1/2) * (2 / (pi k tau_r)) = 1 / (pi k tau_r).
#                  Thereafter (RD), h_k decays as a_r / a = tau_r / tau.
#                  So h_KD->RD^2 = (1 / (pi k tau_r)) * (tau_r / tau)^2 = (k tau_r / pi) * 1 / (k tau)^2.
#                  Compare to pure RD: (1/2) * 1 / (k tau)^2!
#                  RATIO = (k tau_r / pi) / (1/2) = (2 / pi) * (k tau_r) = (2 / pi) * (f / (2 f_r)) = (1 / pi) * (f / f_r)?
#                  WAIT! Carefully track the factor of 2 in H_r = 1/(2 a_r tau_r) vs H_r = 1/(a_r tau_r):
#                  Set k_r = a_r H_r.
#                  In RD (a ~ tau): tau_k = 1/k => at tau_r, a(tau_k)/a_r = tau_k/tau_r = k_r/k.
#                    Wait: h_RD(tau_r) = A_k sin(k/k_r) / (k/k_r) => RMS^2 = A_k^2 * (1/2) * (k_r / k)^2.
#                    Then for tau >> tau_r: RMS^2(tau) = A_k^2 * (1/2) * (k_r / k)^2 * (a_r / a)^2.
#                  In KD (a ~ tau^1/2): k_r = a_r H_r = 1/(2 tau_r) => k tau_r = k / (2 k_r).
#                    For k >> k_r: h_KD(tau_r) = A_k J_0(k / (2 k_r)) ~ A_k sqrt(4 k_r / (pi k)) cos(...).
#                    RMS^2(tau_r) = A_k^2 * (1/2) * (4 k_r / (pi k)) = A_k^2 * (2 / pi) * (k_r / k).
#                    Thereafter (RD): h_k ~ 1/a, so RMS^2(tau) = A_k^2 * (2 / pi) * (k_r / k) * (a_r / a)^2.
#                  EXACT RATIO at same tau >> tau_r (comparing to pure RD at same k):
#                    Omega_GW^KD(k) / Omega_GW^RD(k) = [ (2/pi) (k_r/k) ] / [ (1/2) (k_r/k)^2 ] = (4 / pi) * (k / k_r) = (4 / pi) * (f / f_reh) !
#                  Wait: verify energy density in KD with match of a and a' at tau_r!
#                    At tau = tau_r, k_r = a_r H_r, and rho_tot = 3 H_r^2 M_Pl^2.
#                    Wait: for k >> k_r, both terms contribute: h_k' has cos->-sin so (h_k')^2 + k^2 h_k^2 = 2 k^2 RMS^2.
#                    And for pure RD, (1/2) is from (1/2) sin^2 + (1/2) cos^2 = 1/2.
#                    For KD->RD with h_k(tau_r) = J_0(x) and h_k'(tau_r) = -k J_1(x), where x = k / (2 k_r):
#                      After matching onto RD (a = a_r (1 + H_r a_r (tau - tau_r))):
#                      W(x) = [J_0(x)^2 + J_1(x)^2] * x^2  -> as x -> inf: (2 / (pi x)) * x^2 = (2/pi) x = (1/pi) (k/k_r)?
#                      Wait: check factor of 2 in x = k/(2 k_r) vs RD:
#                        In RD: h(tau) = sin(k tau)/(k tau), so (h^2 + (h'/k)^2) * (k tau)^2 = sin^2 + (cos - sin/(k tau))^2 -> 1!
#                        In KD: J_0(x)^2 + J_1(x)^2 -> (2/(pi x)) (cos^2 + sin^2) = 2/(pi x)!
#                        Multiply by (k/k_r)^2 = (2 x)^2 = 4 x^2:
#                          (2/(pi x)) * 4 x^2 = (8 / pi) x = (4 / pi) * (k / k_r)!!
#                    WAIT: check the factor of 2 in Figueroa & Tanin (2019) arXiv:1905.11960 eq (2.28):
#                      For a sudden transition w=1 -> w=1/3, Figueroa & Tanin find the exact coefficient C = 4/pi?
#                      Or is it Omega_GW h^2(f) = Omega_GW,rad h^2 * (f / f_reh) * (4 / pi) vs (1 / pi) vs (1)?
#                      AND in the integral: \int_{f_reh}^{f_end} d(ln f) (f / f_reh) = (f_end / f_reh) - 1 ≈ f_end / f_reh!
#                      Notice that (1 / 24) * (4 / pi) = 1 / (6 pi), and in some papers (Caprini & Figueroa 2018) the prefactor is written:
#                        Omega_GW^KD(f) = (Omega_r0 h^2 / (6 pi)) * (g_*/g_*0)(g_*s0/g_*s)^(4/3) * (H_*^2 / (pi^2 M_Pl^2)) * (f / f_reh)
#                        Wait: (1/24) * (4/pi) * 2 = 1/(3 pi) vs 1/(6 pi).

# Let's compute N_*^{max} for BOTH Delta N_eff = 0.20 and 0.17, AND test all common normalizations
# to see EXACTLY where 61.998 and 62.672 come from!
def solve_Nstar_max(dNeff_max, coeff_factor, use_exact_dNeff_coeff=False, c_H=1.0):
    """
    coeff_factor is the multiplier on (Omega_GW,rad h^2(f_reh) * (f / f_reh)) in the kination branch.
    Exact sudden-transition Bessel result: coeff_factor = 4/pi = 1.27324.
    Other common normalizations in literature:
      - 1.0 (sharp broken power law without Bessel factor)
      - 2/pi = 0.63662 (factor-of-2 mistake in x = k/(2k_r))
      - 1/pi = 0.31831 (factor-of-4 mistake)
      - 8/pi = 2.54648 (double counting polarizations)
      - 1.0 / (2*pi) or (1/2) * (4/pi)
    """
    bound = (DEL_NEFF_COEFF_EXACT if use_exact_dNeff_coeff else DEL_NEFF_COEFF) * dNeff_max

    def integral_GW(N_star):
        T_reh = T_reh_from_Nstar(N_star)
        r = 12.0 / (N_star**2)
        n_t = -r / 8.0
        f_reh = f_from_T_rad(T_reh)
        f_end = f_end_from_Nstar_Treh(N_star, T_reh, c_H=c_H)
        # Pivot frequency f_* = k_* / (2 pi a_0)
        MPC_IN_CM = 3.08567758149e24
        f_star = (0.05 / MPC_IN_CM) * C_LIGHT_CM_S / (2.0 * math.pi)
        # Reference radiation-era GW amplitude at f_reh (using g_*(T_reh))
        g_r = g_star_fn(T_reh)
        gs_r = g_star_s_fn(T_reh)
        g_factor = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0 / 3.0)
        Om_rad_reh = OMEGA_R0_H2_EXACT * g_factor * (1.0 / 24.0) * (r * A_S_PLANCK) * (f_reh / f_star)**n_t

        # Exact integral over kination branch [f_reh, f_end]:
        # int_{f_reh}^{f_end} d(ln f) coeff * Om_rad_reh * (f / f_reh)^(1 + n_t)
        #   = coeff * Om_rad_reh * ((f_end/f_reh)^(1 + n_t) - 1) / (1 + n_t)
        I_kin = coeff_factor * Om_rad_reh * ((f_end / f_reh)**(1.0 + n_t) - 1.0) / (1.0 + n_t)
        # Add small radiation-era plateau integral [1e-18 Hz, f_reh] (~ 1e-15, totally negligible vs 1e-6)
        I_rad = Om_rad_reh * math.log(f_reh / 1e-18)
        return I_kin + I_rad

    def eq(N_star):
        return math.log(integral_GW(N_star) / bound)

    N_sol = brentq(eq, 55.0, 68.0, xtol=1e-9)
    T_sol = T_reh_from_Nstar(N_sol)
    f_r = f_from_T_rad(T_sol)
    f_e = f_end_from_Nstar_Treh(N_sol, T_sol, c_H=c_H)
    return N_sol, T_sol, f_r, f_e, integral_GW(N_sol)

print(f"{'Normalization':28s} | {'dNeff=0.20 N*':>13s} | {'T_reh (GeV)':>11s} | {'dNeff=0.17 N*':>13s} | {'T_reh (GeV)':>11s}")
print("-" * 92)
t1_results = {}
for name, cf in [
    ("Exact sudden Bessel (4/pi)",   4.0 / math.pi),
    ("Sharp BPL (1.0)",              1.0),
    ("2/pi (x-def 1/2)",             2.0 / math.pi),
    ("1/pi (1/4 factor)",            1.0 / math.pi),
    ("8/pi (2x Bessel)",             8.0 / math.pi),
    ("Smooth transition (0.85*4/pi)",0.85 * 4.0 / math.pi),
]:
    n20, t20, fr20, fe20, I20 = solve_Nstar_max(0.20, cf)
    n17, t17, fr17, fe17, I17 = solve_Nstar_max(0.17, cf)
    t1_results[name] = {
        "coeff_factor": cf,
        "dNeff_0.20": {"N_star_max": n20, "T_reh_GeV": t20, "f_reh_Hz": fr20, "f_end_Hz": fe20, "I_GW": I20},
        "dNeff_0.17": {"N_star_max": n17, "T_reh_GeV": t17, "f_reh_Hz": fr17, "f_end_Hz": fe17, "I_GW": I17},
    }
    print(f"{name:28s} | {n20:13.4f} | {t20:11.4e} | {n17:13.4f} | {t17:11.4e}")

# Also test the exact difference between W40 (62.672) and W39 (61.998):
# 62.672 - 61.998 = 0.674 e-folds!
# In kination, I_GW ~ (f_end / f_reh) ~ (H_end / H_reh)^(2/3) ~ exp(4 N_*)!
# Check: exp(4 * 0.674) = exp(2.696) = 14.8x !!
# WAIT A SECOND! 0.674 e-folds is NOT a factor of 4/pi (which only shifts N_* by ln(4/pi)/4 = 0.060 e-folds!)!
# Let's check what DOES shift N_* by 0.674 e-folds (or ~15x in I_GW)!
print("\n=== T1 SENSITIVITY ANALYSIS (EXPLAINING 61.998 vs 62.672 = 0.674 e-folds) ===")
# What is dN_* / d(ln I_GW)?
n_a, t_a, _, _, _ = solve_Nstar_max(0.20, 4.0/math.pi)
n_b, t_b, _, _, _ = solve_Nstar_max(0.20, 2.0 * 4.0/math.pi)
print(f"Shift in N_* for factor of 2 in I_GW: {n_b - n_a:+.4f} e-folds")
print(f"Factor in I_GW corresponding to 0.674 e-folds: {math.exp((62.672 - 61.998) / abs(n_b - n_a) * math.log(2)):.2f}x")
print(f"Check exact N_* shift for c_H = 0.5 vs 1.0 (H_end = c_H * H_*):")
for c_H in [0.5, 1.0 / math.sqrt(2.0), 1.0, math.sqrt(2.0), 2.0]:
    n_c, t_c, _, _, _ = solve_Nstar_max(0.20, 4.0 / math.pi, c_H=c_H)
    print(f"  c_H={c_H:.3f}: N_*^max(0.20) = {n_c:.4f}, T_reh = {t_c:.4e} GeV")

# Check g_*(T_reh) constant vs temperature-dependent, and check T_reh at BBN (5 MeV)
print("\nCheck exact T_reh(N_* = 61.998) and T_reh(N_* = 62.672):")
for n_test in [61.998, 62.672]:
    tr = T_reh_from_Nstar(n_test)
    fr = f_from_T_rad(tr)
    fe = f_end_from_Nstar_Treh(n_test, tr)
    r = 12.0 / n_test**2
    n_t = -r / 8.0
    g_r, gs_r = g_star_fn(tr), g_star_s_fn(tr)
    g_fac = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0/3.0)
    f_star = (0.05 / 3.08567758149e24) * C_LIGHT_CM_S / (2.0 * math.pi)
    om_reh = OMEGA_R0_H2_EXACT * g_fac * (1.0/24.0) * (r * A_S_PLANCK) * (fr/f_star)**n_t
    I_kin = (4.0/math.pi) * om_reh * ((fe/fr)**(1.0+n_t) - 1.0) / (1.0+n_t)
    print(f"  N_* = {n_test:.3f}: T_reh = {tr:.4e} GeV ({tr*1e3:.2f} MeV), g*={g_r:.2f}, "
          f"f_reh={fr:.3e} Hz, f_end={fe:.3e} Hz, I_kin(4/pi)={I_kin:.4e}, dNeff={I_kin/DEL_NEFF_COEFF:.4f}")

# Check exact T_reh = 1 MeV, 4 MeV, 5 MeV, 10 MeV -> N_*
print("\nCheck N_* for standard BBN reheating temperatures:")
MPC_IN_CM = 3.08567758149e24
k_star_GeV = (0.05 / MPC_IN_CM) * HBAR_C_GEV_CM
for T_bbn in [1e-3, 4e-3, 5e-3, 10e-3, 100e-3, 1.0]:
    def res_n(N):
        Hs = H_star_GeV(N)
        g_r, gs_r = g_star_fn(T_bbn), g_star_s_fn(T_bbn)
        Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (T_bbn**2) / M_PL_REDUCED
        return (math.log(Hs / k_star_GeV) + (1/3)*math.log(Hr/Hs) + (1/3)*math.log(G_STAR_S0/gs_r) + math.log(T0_GEV/T_bbn)) - N
    n_bbn = brentq(res_n, 50.0, 75.0)
    print(f"  T_reh = {T_bbn*1e3:6.1f} MeV -> N_* = {n_bbn:.4f}")

elapsed = time.time() - t0
print(f"\nTotal runtime: {elapsed:.2f} s")

# Save full JSON results
output = {
    "meta": {
        "task": "Wave 41 Track A4: T1 PGW Kination Ceiling & T7 Exact Gondolo-Gelmini ODE",
        "date": "2026-12-22",
        "runtime_sec": round(elapsed, 3),
    },
    "T7_audit": {
        "m_S_ref_GeV": m_S_ref,
        "f_N": F_N_DEFAULT,
        "Omega_DM_h2": OMEGA_DM_H2_PLANCK,
        "cases_at_20TeV": cases_20TeV,
        "sigmav_rel_ratio_K1K2": _test_ratios,
        "mass_scan": t7_scan,
        "LZ2024_crossings_TeV": lz_crossings,
        "unitarity_ceilings_TeV": unitarity_ceilings,
        "reconciliation_ratios": {
            "W39_over_W40_sigmav": 2.6027e-26 / 2.1746e-26,
            "offset_pct": (2.6027e-26 - 2.1746e-26) / 2.6027e-26 * 100.0,
            "W40_sigmaSI_over_sigmav": 8.705e-46 / 2.1746e-26,
            "W39_sigmaSI_over_sigmav": 1.042e-45 / 2.6027e-26,
            "exact_sigmaSI_over_sigmav_20TeV": sigma_SI_from_sigmav(20000.0, 1.0),
        }
    },
    "T1_audit": {
        "A_s": A_S_PLANCK,
        "Omega_r0_h2": OMEGA_R0_H2_EXACT,
        "del_Neff_coeff_prompt": DEL_NEFF_COEFF,
        "del_Neff_coeff_exact": DEL_NEFF_COEFF_EXACT,
        "results_by_normalization": t1_results,
    }
}

with open("reconcile_t1_t7_results.json", "w") as f:
    json.dump(output, f, indent=2)
print("Saved reconcile_t1_t7_results.json")
