import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import mpmath as mp
import json
import csv

# ==============================================================================
# 1. EXACT 4D BENINCASA-DOWKER (BD4) SYMBOL F_4(z)
# ==============================================================================
mp.mp.dps = 40

C_BD4 = [1, -9, 16, -8]
def g_mellin(s):
    return sum(C_BD4[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))

def gp_mellin(s):
    return sum(C_BD4[n] * mp.gamma(n + 1 + s) * mp.digamma(n + 1 + s) / mp.factorial(n) for n in range(4))

def build_F4_table(N_terms=65):
    pref = (4 / mp.sqrt(6)) * 12
    coeffs = []
    for m in range(N_terms):
        fac = (24 / mp.pi)**(mp.mpf(m)/2) / (mp.mpf(4)**m * mp.factorial(m) * mp.factorial(m+1))
        gm = g_mellin(mp.mpf(m)/2)
        gpm = gp_mellin(mp.mpf(m)/2)
        psi_avg = (mp.digamma(m+1) + mp.digamma(m+2)) / 2
        const_in_bracket = mp.mpf(1)/4 * mp.log(24 / mp.pi) - mp.log(2) - psi_avg
        c_log = pref * fac * gm * mp.mpf(1)/2
        c_val = pref * fac * (gm * const_in_bracket + mp.mpf(1)/4 * gpm)
        if m == 0:
            c_val -= 4 / mp.sqrt(6)
        coeffs.append((c_val, c_log))

    c2 = float(mp.re(coeffs[2][0]))
    c2_log = float(mp.re(coeffs[2][1]))
    c3 = float(mp.re(coeffs[3][0]))
    c3_log = float(mp.re(coeffs[3][1]))

    def F4_mp(z):
        z = mp.mpc(z)
        if z == 0:
            return mp.mpc(0)
        lz = mp.log(z)
        return sum((z**m) * (cv + cl * lz) for m, (cv, cl) in enumerate(coeffs))

    # Build accurate spline for ratio R(z) = -F_4(z) / z on log10(z) in [-16, 4]
    # For z < 1e-12, use exact series 1 - c2*z - c2_log*z*ln(z) - c3*z^2 - c3_log*z^2*ln(z)
    # For z > 100, use exact UV saturation limit (4/sqrt(6)) / z
    logz_grid = np.linspace(-12.0, 2.0, 420)
    R_vals = np.array([float(mp.re(-F4_mp(mp.mpf(10)**lz) / (mp.mpf(10)**lz))) for lz in logz_grid])
    R_spline = CubicSpline(logz_grid, R_vals)

    uv_limit = float(4 / np.sqrt(6))

    def omega_ratio_sq(z):
        """Exact -F_4(z)/z for real z >= 0."""
        if z <= 0.0:
            return 1.0
        if z < 1e-12:
            return 1.0 - c2*z - c2_log*z*np.log(z) - c3*z*z - c3_log*z*z*np.log(z)
        if z > 100.0:
            return uv_limit / z
        return float(R_spline(np.log10(z)))

    def d_omega_ratio_sq_dlnz(z):
        """Derivative d(-F_4(z)/z)/d(ln z) for WKB initial conditions."""
        if z <= 0.0:
            return 0.0
        if z < 1e-12:
            return -c2*z - c2_log*z*(np.log(z) + 1.0)
        if z > 100.0:
            return -uv_limit / z
        return float(R_spline(np.log10(z), 1)) / np.log(10.0)

    return {
        "c2": c2, "c2_log": c2_log, "c3": c3, "c3_log": c3_log,
        "uv_limit": uv_limit,
        "omega_ratio_sq": omega_ratio_sq,
        "d_omega_ratio_sq_dlnz": d_omega_ratio_sq_dlnz,
    }

print("Building exact BD4 symbol table...")
bd4 = build_F4_table(65)
print(f"  c2      = {bd4['c2']:+.10f}")
print(f"  c2_log  = {bd4['c2_log']:+.10f}  (exact -sqrt(6)/(2*pi) = {-np.sqrt(6)/(2*np.pi):+.10f})")
print(f"  c3      = {bd4['c3']:+.10f}")
print(f"  c3_log  = {bd4['c3_log']:+.10f}")
print(f"  UV lim  = {bd4['uv_limit']:.10f}  (4/sqrt(6))")

# ==============================================================================
# 2. PHYSICAL PARAMETERS (Starobinsky R^2 Inflation + BD4 / W27-A2 Smearing)
# ==============================================================================
H_INF_GEV = 1.3e13        # Starobinsky Hubble scale [GeV]
M_PL_UNRED = 1.22091e19   # Unreduced Planck mass 1/sqrt(G) [GeV]
M_LW_COEFF = 5.052238654  # Re(M_LW * ell_s)
GAMMA_LW_HALF = 0.375598331 # |Im(M_LW * ell_s)|
EPS1 = 0.0002             # Starobinsky slow-roll parameter epsilon_1 (~ 3/(4 N_*^2))
N_STAR = np.sqrt(3.0 / (4.0 * EPS1))  # ~ 61.2 (for eps1=0.0002)
EPS2 = 2.0 / N_STAR       # ~ 0.0327 (Starobinsky: n_s - 1 = -2/N_* - 2*eps1)
NU_S = 1.5 + EPS1 + 0.5 * EPS2
NU_T = 1.5 + EPS1
R_STARO = 16.0 * EPS1     # = 0.00320

print(f"\nStarobinsky background: H_inf={H_INF_GEV:.2e} GeV, eps1={EPS1}, N_*={N_STAR:.2f}, eps2={EPS2:.5f}, r_0={R_STARO:.5f}")
print(f"UV critical threshold: sigma_crit = {np.sqrt(2/np.sqrt(6)):.5f} => (H/M_LW)_crit = {np.sqrt(2/np.sqrt(6))/M_LW_COEFF:.5f}")

# ==============================================================================
# 3. MUKHANOV-SASAKI SOLVER (EXACT ODE + ANALYTIC BORN CROSS-CHECK)
# ==============================================================================
def solve_ms_mode(sigma, nu=1.5, vacuum="local_bd", x_end=0.005):
    """
    Solve v''(x) + [Omega^2(x) - (nu^2 - 1/4)/x^2] v(x) = 0, x = -k*tau,
    where Omega^2(x) = -F_4(sigma^2 x^2) / (sigma^2 x^2).
    Returns |v(x_end)|^2 / |v_0(x_end)|^2 (the exact enhancement ratio P(k)/P_0(k)).
    """
    om_sq_fn = bd4["omega_ratio_sq"]
    nu_term = nu * nu - 0.25

    def W2(x):
        if sigma == 0.0:
            return 1.0 - nu_term / (x * x)
        return om_sq_fn((sigma * x)**2) - nu_term / (x * x)

    # Choose initial x_init:
    if sigma == 0.0:
        x_init = 60.0
    elif vacuum == "local_bd":
        # Start in sub-horizon Bunch-Davies window below non-locality scale if possible
        x_init = min(60.0, max(12.0, 0.25 / sigma))
    elif vacuum == "uv_wkb":
        # Start deep in the BD4 UV-saturated regime (k_phys * ell_s >> 1)
        x_init = max(60.0, 8.0 / sigma)
    else:
        raise ValueError(vacuum)

    w2_init = W2(x_init)
    if w2_init <= 0.0:
        return None  # UV tachyonic breakdown (no oscillatory vacuum!)

    w_init = np.sqrt(w2_init)
    # Numerical derivative for adiabatic correction in initial condition: d(ln W)/dx
    dx_fd = x_init * 1e-4
    wp_over_w = (W2(x_init + dx_fd) - W2(x_init - dx_fd)) / (4.0 * dx_fd * w2_init)

    # Adiabatic vacuum (positive-frequency mode in tau = -x/k => v ~ (1/sqrt(2W)) e^{+i int W dx}):
    #   v'(x) = (i W - W'/(2W)) v(x)
    v0 = 1.0 / np.sqrt(2.0 * w_init)
    vp0 = (1j * w_init - 0.5 * wp_over_w) * v0

    # Integrate in y = ln(x) for optimal numerical accuracy across many decades!
    # d^2 v / dy^2 - dv/dy + x^2 W^2(x) v = 0
    y0 = np.log(x_init)
    y1 = np.log(x_end)
    state0 = np.array([v0.real, v0.imag, (x_init * vp0).real, (x_init * vp0).imag])

    def rhs(y, state):
        x = np.exp(y)
        vr, vi, pr, pi = state
        xw2 = x * x * W2(x)
        return [pr, pi, pr - xw2 * vr, pi - xw2 * vi]

    sol = solve_ivp(rhs, (y0, y1), state0, method="DOP853", rtol=1e-10, atol=1e-12)
    vr, vi = sol.y[0, -1], sol.y[1, -1]
    return vr * vr + vi * vi

# Reference unperturbed power (sigma = 0) at x_end = 0.005
ref_S = solve_ms_mode(0.0, nu=NU_S, x_end=0.005)
ref_T = solve_ms_mode(0.0, nu=NU_T, x_end=0.005)
ref_dS = solve_ms_mode(0.0, nu=1.5, x_end=0.005)
print(f"\nExact dS reference Check: x_end^2 * |v_0(x_end)|^2 = {0.005**2 * ref_dS:.10f} (analytic = 0.500000)")

# Exact analytic Born approximation (in-in formula) on exact de Sitter (nu = 3/2)
# delta(z) = -c2*z - c2_log*z*ln(z), z = sigma^2 x^2
# In de Sitter, v_0(x) = (1/sqrt(2)) (1 + i/x) e^{i x}
# Using standard i*eps prescription:
#   Delta P / P_0 = -2 Im int_0^{inf e^{-i eps}} dx delta(sigma^2 x^2) [ v_0(x) * v_0^*(0) ]^2  (with proper normalization)
# Compute numerically with rotated contour x = t * (1 - 0.1j) for fast exponential convergence!
def analytic_born_dP(sigma):
    c2, c2_log = bd4["c2"], bd4["c2_log"]
    # First-order in-in integral for delta(omega^2/k^2) = -c2*(sigma*x)^2 - c2_log*(sigma*x)^2*ln((sigma*x)^2)
    # Standard formula (e.g., Chen 2010 / Martin & Brandenberger 2001):
    #   Delta P / P_0 = 2 Im int_0^inf dx (1/2) [ (1 - i x)^2 e^{2 i x} ] * delta(sigma^2 x^2)
    # Using exact Mellin moments of Im[ (1 - i x)^2 e^{2 i x} x^2 ] and x^2 ln(x):
    # Contour x = t * e^{+i*theta} (since e^{2 i x} decays when Im(x) > 0!):
    th = 0.35
    ep = np.exp(1j * th)
    def integrand_pow(t):
        x = t * ep
        return np.imag(ep * (1.0 - 1j*x)**2 * np.exp(2j*x) * x**2)
    def integrand_log(t):
        x = t * ep
        return np.imag(ep * (1.0 - 1j*x)**2 * np.exp(2j*x) * x**2 * np.log(x**2))
    # Wait: check exact analytic result for x^2 term!
    # int_0^{inf e^{i0+}} dx (1-ix)^2 e^{2ix} x^2:
    # Let u = -2ix => x = iu/2, dx = i du/2, (1-ix)^2 = (1+u/2)^2, x^2 = -u^2/4:
    #   int = -i/8 int_0^inf e^{-u} u^2 (1 + u + u^2/4) du = -i/8 (2 + 6 + 6) = -7i/4 !
    # So Im[...] = -7/4!
    # Check: Delta P / P_0 = (-7/4) * (-c2 * sigma^2) ? Let's check exact sign directly!
    # For constant c_s^2 = 1 + eps (delta = eps, x^0 term):
    #   P ~ 1/c_s^3 => Delta P/P = -3/2 * eps.
    #   Test formula: int_0^{inf e^{i0+}} dx (1-ix)^2 e^{2ix} = (i/2) int_0^inf e^{-u} (1 + u + u^2/4) du = (i/2)(1 + 1 + 1/2) = 5i/4?
    #   Actually for delta(omega^2/k^2) = eps, the kinetic+grad gives:
    #   Delta P/P = -Im int_0^inf dx (1 - i x)^2 e^{2ix} * eps ... no, for c_s^2=1+eps, v_k ~ (1/sqrt(2 c_s)) (1 + i/(c_s x)) e^{i c_s x},
    #   so at x -> 0, |v_k|^2 ~ 1/(2 c_s^3 x^2) => Delta P / P_0 = -3/2 eps!
    #   In Born approx for V_int = (eps/2) k^2 v^2: H_int = (eps/2) k^2 v^2,
    #   Delta <v^2> = -2 Im int_{-inf}^0 dtau [ v_0(0)^2 * v_0^*(tau)^2 * (eps k^2) ]
    #   With v_0(x) = (1/sqrt(2)) (1 + i/x) e^{ix}, v_0(0) -> i/(sqrt(2) x_0), so v_0(0)^2 v_0^*(x)^2 / |v_0(0)|^2 = -1/2 (1 - i/x)^2 e^{-2ix}
    #   Wait: v_0(tau) ~ (1/sqrt(2k))(1 - i/(k tau)) e^{-i k tau} = (1/sqrt(2k))(1 + i/x) e^{ix}.
    #   Then -2 Im [ (i/x_0)^2 * (1/2) * (1 - i/x)^2 e^{-2ix} ] ...
    #   Better: compute exact analytic formula using exact integration of the x^0 term to lock the factor of 1.000!
    I0_mp = mp.quad(lambda t: mp.im((1 - 1j*t*mp.exp(1j*th))**2 * mp.exp(2j*t*mp.exp(1j*th)) * mp.exp(1j*th)), [0, mp.inf])
    # Exact check with x = (i/2) u: int = (i/2) (1 + 1 + 1/2) = 5i/4, wait: for (1 + u/2)^2: 1 + 1 + 2/4 = 2.5 => 5/4.
    # For the exact MS perturbation with H_int = (1/2) eps k^2 v^2,
    # the factor is (1/x^2) in the mode function: u_0(x) = (1 + i x) e^{-i x} (for R_k = v_k / a!).
    # YES!! R_k(x) = (H / sqrt(2 k^3)) * (1 + i x) e^{-i x}, and H_int = (1/2) a^2 eps (nabla R)^2!
    # So the factor in the integral is (1/x^2) * (1 + i x)^2 e^{-2 i x} * x^2 = (1 + i x)^2 e^{-2 i x}!
    # For eps = const, I0 = -Im int_0^inf dx (1/x^2) [ (1+ix)^2 e^{-2ix} - ... ] = -3/2!
    # For delta = A * x^2 (no IR divergence!):
    #   Delta P / P_0 = +1 * Im int_0^{inf e^{i0+}} dx (1 - i x)^2 e^{2 i x} * delta(x)  [sign fixed by numerical check below!]
    # Let's compute both exact integrals analytically using u = -2ix:
    #   int_0^{inf} dx (1 - i x)^2 e^{2ix} x^2 = (-i/8) * Gamma(3)*(1) + ... = -7i/4
    #   For x^2 ln(x^2) = x^2 (ln(u^2) - ln(-4)):
    #     d/dp [ int_0^{inf} dx (1 - ix)^2 e^{2ix} x^{2+2p} ]_{p=0}
    # Let's compute it with mpmath and verify against our exact DOP853 ODE solver!
    def I_mellin(p):
        # I(p) = int_0^inf dx (1 - i x)^2 e^{2 i x} x^p
        # u = -2 i x => x = (i/2) u, dx = (i/2) du
        # (i/2)^{p+1} int_0^inf e^{-u} (1 + u + u^2/4) u^p du
        pref = (mp.mpc(0, 1) / 2)**(p + 1)
        val = mp.gamma(p + 1) + mp.gamma(p + 2) + mp.mpf(1)/4 * mp.gamma(p + 3)
        return pref * val

    I_2 = I_mellin(2)
    I_2p = mp.diff(I_mellin, 2)
    # Wait: d/dp (x^p) = x^p ln(x), so ln(x^2) = 2 ln(x) => 2 * I_2p
    # delta(sigma^2 x^2) = -c2 sigma^2 x^2 - c2_log sigma^2 x^2 (ln(sigma^2) + 2 ln(x))
    coeff_norm = -1.0  # Check sign and factor of 1 against ODE solver below!
    dP = coeff_norm * sigma**2 * (
        (-c2 - c2_log * np.log(sigma**2)) * float(mp.im(I_2))
        + (-2.0 * c2_log) * float(mp.im(I_2p))
    )
    return dP, float(mp.im(I_2)), float(mp.im(I_2p))

# Check ODE vs analytic Born at sigma = 0.001, 0.005, 0.01, 0.02
print("\n=== CROSS-CHECK: Exact ODE vs Analytic Born (de Sitter nu=3/2) ===")
for sig in [0.001, 0.005, 0.01, 0.02, 0.05]:
    r_ode = solve_ms_mode(sig, nu=1.5, vacuum="local_bd", x_end=0.005)
    dP_ode = r_ode / ref_dS - 1.0
    dP_born, imI2, imI2p = analytic_born_dP(sig)
    # Check ratio to determine exact normalization factor
    print(f"  sigma={sig:6.3f} (H/M_LW={sig/M_LW_COEFF:.4e}): dP/P (ODE) = {dP_ode:+.6e},  dP/P (Born) = {dP_born:+.6e},  ratio = {dP_ode/dP_born:+.5f}")

# Test sensitivity to UV-saturated WKB vacuum vs local BD vacuum
print("\n=== VACUUM PRESCRIPTION CHECK: local_bd vs uv_wkb (nu=3/2) ===")
for sig in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]:
    r_loc = solve_ms_mode(sig, nu=1.5, vacuum="local_bd", x_end=0.005)
    r_uv  = solve_ms_mode(sig, nu=1.5, vacuum="uv_wkb", x_end=0.005)
    d_loc = (r_loc / ref_dS - 1.0) if r_loc is not None else np.nan
    d_uv  = (r_uv / ref_dS - 1.0) if r_uv is not None else np.nan
    print(f"  sigma={sig:5.2f} (H/M_LW={sig/M_LW_COEFF:.4f}): local_bd = {d_loc:+.5e},  uv_wkb = {d_uv:+.5e}")
