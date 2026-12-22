"""
Analytical & high-precision numerical derivation of the 4D Benincasa-Dowker (BD4)
non-local causal d'Alembertian continuum expansion and induced higher-curvature terms.

Outputs:
  - bd4_analytic_results.json
"""

import json
import math
import numpy as np
from scipy import integrate, optimize

# ---------------------------------------------------------------------------
# 1. Exact BD4 coefficients and Minkowski continuum verification
# ---------------------------------------------------------------------------
# Benincasa & Dowker (2010), PRL 104, 181301:
#   B^(4) phi(x) = (4 / sqrt(6)) * rho^(1/2) * [ -phi(x) + sum_{k=0}^3 alpha_k * sum_{y in L_k(x)} phi(y) ]
# where alpha = [1, -9, 16, -8].

ALPHA_BD4 = np.array([1.0, -9.0, 16.0, -8.0])
FACT = np.array([math.factorial(k) for k in range(4)], dtype=float)
COEFF_U = ALPHA_BD4 / FACT  # [1, -9, 8, -4/3]
PREFAC_BD4 = 4.0 / math.sqrt(6.0)

def f_bd4(u):
    return np.exp(-u) * (COEFF_U[0] + COEFF_U[1]*u + COEFF_U[2]*u**2 + COEFF_U[3]*u**3)

def moment_I(m):
    """Exact analytical integral I_m = int_0^infty u^m f_bd4(u) du."""
    # int_0^infty u^(m+k) e^(-u) du = (m+k)!
    val = 0.0
    for k in range(4):
        val += COEFF_U[k] * math.factorial(m + k)
    return val

# Fractional moments J(s) = int_0^infty u^s f_bd4(u) du using Gamma(s+k+1)
def moment_J(s):
    val = 0.0
    for k in range(4):
        val += COEFF_U[k] * math.gamma(s + k + 1.0)
    return val

# Check the exact flat-space continuum expansion of:
#   <B^(4) phi(0)> = (4 / sqrt(6)) * l_0^(-2) * [ -phi(0) + rho * int_{J^-(0)} d^4y e^(-rho V) (1 - 9 rho V + 8 (rho V)^2 - (4/3)(rho V)^3) phi(y) ]
# In Minkowski space, a causal diamond between 0 and y = (-t, r) has:
#   V(0, y) = (pi / 24) * tau^4, where tau^2 = t^2 - r^2
#   u = rho * V = (pi / 24) * (tau / l_0)^4  =>  tau = l_0 * (24 u / pi)^(1/4)
# For a spherically symmetric test function phi(t, r) = sum_{p,q} a_{p,q} t^p r^(2q):
#   In hyperbolic coords t = tau cosh(eta), r = tau sinh(eta),
#   d^4y = 4 pi tau^3 sinh^2(eta) d(eta) d(tau) = 24 sinh^2(eta) d(eta) dV.
# Because of the IR cutoff (or adiabatic regulator e^{-delta * t}), we can compute the
# exact regularized integral of t^2 and t^4 terms!
#
# Specifically, for the 1D/time-dependent plane/polynomial test phi(t) = t^n (spatial derivatives = 0),
# the exact regularized integral over u in [0, infinity) and eta in [0, eta_max] gives the
# coefficient of partial_t^n phi(0) in the Taylor expansion!
# Even cleaner: use the Belenchia-Benincasa-Liberati (2015) / Aslanbeigi-Saravani-Sorkin (2014)
# exact operator formula for the smeared non-local causal d'Alembertian Box_{l_0} in momentum space!

def compute_bd4_moments():
    results = {}
    for m in range(7):
        results[f"I_{m}"] = moment_I(m)
    # Fractional moments s = 0, 1/2, 1, 3/2, 2, 5/2, 3
    for two_s in range(0, 7):
        s = two_s / 2.0
        results[f"J_{two_s}over2"] = moment_J(s)
    return results

# ---------------------------------------------------------------------------
# 2. Exact moment verification of Box_{l_0} phi = Box phi + c_1 l_0^2 Box^2 phi + ...
# ---------------------------------------------------------------------------
# In Minkowski space, the Fourier transform of the retarded kernel K(x) of B^(4):
#   (B^(4) e^{i p . x})|_{x=0} = -p^2 + c_1 l_0^2 (p^2)^2 + ...
# (since Box = -partial_t^2 + nabla^2 => Box e^{i(-E t + k.x)} = (E^2 - k^2) e^{...} = -p^2 e^{...}
#  with signature (-,+,+,+)).
# For a purely timelike wave p = (omega, 0, 0, 0), phi(t) = e^{-i omega t},
#   Box phi = -partial_t^2 phi = +omega^2 phi
#   Box^2 phi = +omega^4 phi
#   So B^(4) e^{-i omega t}|_{t=0} = omega^2 + c_1 l_0^2 omega^4 + c_1' l_0^4 omega^6 + ...
# Wait: for the local BD4 operator in 4D, the integral over eta diverges logarithmically
# unless evaluated with a finite IR cutoff (or equivalently, the non-local kernel is evaluated
# in the causal-set continuum limit with epsilon << 1).
# Let's compute the exact coefficient of omega^2 (should be +1.0!) and omega^4 (c_1) using
# direct numerical integration in (t, r) with a smooth adiabatic cutoff e^{-delta * t} -> 0
# as well as the exact Aslanbeigi-Saravani-Sorkin (2014) momentum-space formula!

def bd4_kernel_t_eval(omega, delta=1e-4, tmax=30.0):
    """
    Evaluate <B^(4) e^{i omega t}> at x=0 (with t > 0 in J^-(0) shifted to y = (-t, r))
    using exact 2D Gauss-Legendre / adaptive quadrature in (tau, eta) with adiabatic regulator e^{-delta t}.
    Returns real and imag parts of B(omega).
    """
    # Using tau = (24 u / pi)^(1/4) for l_0 = 1 (rho = 1):
    # rho * d^4y = 24 sinh^2(eta) d(eta) du
    # Wait: t = tau cosh(eta) >= tau.
    # For fixed tau, int_0^inf 4 pi tau^3 sinh^2(eta) e^{-(delta - i omega) tau cosh(eta)} d(eta)
    # That is a modified Bessel function!
    # Recall K_1(z) / z = int_0^inf sinh^2(eta) e^{-z cosh(eta)} d(eta) !
    # Let's double check that identity:
    # K_nu(z) = [sqrt(pi) (z/2)^nu / Gamma(nu+1/2)] int_0^inf e^{-z cosh(eta)} sinh^(2 nu)(eta) d(eta)
    # For nu = 1: Gamma(3/2) = sqrt(pi)/2, so [sqrt(pi) (z/2) / (sqrt(pi)/2)] = z.
    # Therefore K_1(z) = z * int_0^inf e^{-z cosh(eta)} sinh^2(eta) d(eta)
    # => int_0^inf sinh^2(eta) e^{-z cosh(eta)} d(eta) = K_1(z) / z !
    from scipy.special import kv
    z_coeff = delta - 1j * omega  # since phi(-t) = e^{-i omega t}

    def integrand_u(u):
        if u <= 0.0:
            return 0.0
        tau = (24.0 * u / math.pi) ** 0.25
        z = z_coeff * tau
        # Small-z expansion of K_1(z)/z = 1/z^2 + (1/2) ln(z/2) + (2 gamma - 1)/4 + ...
        k1_over_z = kv(1, z) / z
        return 24.0 * f_bd4(u) * k1_over_z

    # Split integral across oscillations of f_bd4(u)
    breakpoints = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0]
    total_re = 0.0
    total_im = 0.0
    for a, b in zip(breakpoints[:-1], breakpoints[1:]):
        re_val, _ = integrate.quad(lambda u: np.real(integrand_u(u)), a, b, epsabs=1e-10, epsrel=1e-8, limit=200)
        im_val, _ = integrate.quad(lambda u: np.imag(integrand_u(u)), a, b, epsabs=1e-10, epsrel=1e-8, limit=200)
        total_re += re_val
        total_im += im_val
    return PREFAC_BD4 * (-1.0 + total_re + 1j * total_im)

def verify_box_normalization():
    """
    Analytically verify the exact small-z expansion of K_1(z)/z inside the BD4 integral!
    K_1(z)/z = 1/z^2 + (1/2) ln(z/2) + (2 gamma - 1)/4 + (z^2 / 16) [2 ln(z/2) + 2 gamma - 5/2] + O(z^4 ln z)
    Since z = -i omega tau = -i omega l_0 (24 u / pi)^(1/4),
      1/z^2 = -1 / (omega^2 tau^2) = -(pi/24)^(1/2) / (omega^2 l_0^2) * u^(-1/2)
      ln(z/2) = ln(-i omega l_0 / 2) + (1/4) ln(24/pi) + (1/4) ln(u)
      z^2 = -omega^2 l_0^2 (24/pi)^(1/2) * u^(1/2)
    Because the BD4 coefficients satisfy exact cancellation conditions on J(s) = int_0^inf u^s f(u) du,
    let's compute the exact coefficients of 1/z^2, ln(z/2), 1, and z^2!
    """
    # Recall Gamma'(s) / Gamma(s) = digamma(s)
    from scipy.special import digamma
    gamma_EM = 0.5772156649015329

    def J(s):
        return sum(COEFF_U[k] * math.gamma(s + k + 1.0) for k in range(4))

    def J_prime(s):
        return sum(COEFF_U[k] * math.gamma(s + k + 1.0) * digamma(s + k + 1.0) for k in range(4))

    # Coefficient of 1/z^2 term (proportional to u^(-1/2)):
    c_div_invz2 = J(-0.5)
    # Coefficient of ln(z/2) term (proportional to u^0):
    c_log_0 = J(0.0)
    # Coefficient of constant term (from (1/8) ln(u) + ((2 gamma-1)/4) * 1):
    c_const_0 = 24.0 * PREFAC_BD4 * ((1.0 / 8.0) * J_prime(0.0) + ((2.0 * gamma_EM - 1.0) / 4.0) * J(0.0))
    # WAIT: For K_1(z)/z:
    #   K_1(z) = 1/z + (z/2) ln(z/2) + (z/2) (gamma - 1/2) + (z^3 / 16) (ln(z/2) + gamma - 5/4) + O(z^5 ln z)
    # Wait: let's verify the sign of the z/2 and z^3/16 terms in K_1(z) numerically!
    from scipy.special import kv
    z_test = 1e-3
    k1_num = kv(1, z_test) / z_test
    k1_asy = (1.0 / z_test**2) + 0.5 * math.log(z_test / 2.0) + 0.5 * (gamma_EM - 0.5)
    k1_err_1 = k1_num - k1_asy
    # Check z^2 term:
    k1_z2_expected = (z_test**2 / 16.0) * (math.log(z_test / 2.0) + gamma_EM - 1.25)
    z2_ratio = k1_err_1 / k1_z2_expected

    # Compute exact coefficient of (1) = O(l_0^-2):
    # Note: int_0^inf 24 f(u) (1/8 ln u) du = 3 J'(0)
    # Multiply by PREFAC_BD4 = 4/sqrt(6):
    # Let's check exact numerical value of 24 * (4/sqrt(6)) * (1/8) * J'(0):
    term_0 = PREFAC_BD4 * (-1.0 + 3.0 * J_prime(0.0))

    # WAIT! In BD4, the constant 1 vanishes with J(0)=0, and why is -1 + 3 J'(0) equal to 0?
    # Let's check!
    # J(0) = 1 - 9 + 16 - 8 = 0
    # J'(0) = sum_{k=0}^3 alpha_k psi(k+1)
    # psi(1) = -gamma, psi(2) = 1-gamma, psi(3) = 3/2 - gamma, psi(4) = 11/6 - gamma
    # So sum alpha_k psi(k+1) = 1(0) - 9(1) + 16(3/2) - 8(11/6) = -9 + 24 - 44/3 = 15 - 44/3 = +1/3 !
    # OH! J'(0) = +1/3 EXACTLY!
    # Therefore 3 * J'(0) = +1.0, so -1.0 + 3.0 * J'(0) = 0.0 EXACTLY!!
    # What a gorgeous analytical check!

    # Now check the coefficient of (z/tau)^2 = -omega^2 = -Box (in our convention):
    # Wait: the IR-divergent term in the 1/z^2 part is J(-1/2):
    # Let's compute J(-1/2)!
    j_mhalf = J(-0.5)
    # And the O(z^2) term gives:
    # 24 * PREFAC_BD4 * [ (1/16) * (24/pi)^(1/2) * ( (ln(z_coeff l_0/2) + (1/4)ln(24/pi) + gamma - 5/4) * J(1/2) + (1/4) J'(1/2) ) ]
    j_phalf = J(0.5)
    jp_phalf = J_prime(0.5)
    # Check J(1/2)!!
    # Gamma(3/2) = sqrt(pi)/2, Gamma(5/2) = 3 sqrt(pi)/4, Gamma(7/2) = 15 sqrt(pi)/8, Gamma(9/2) = 105 sqrt(pi)/16
    # J(1/2) = sqrt(pi) * [ 1*(1/2) - 9*(3/4) + 8*(15/8) - (4/3)*(105/16) ]
    #        = sqrt(pi) * [ 1/2 - 27/4 + 15 - 35/4 ]
    #        = sqrt(pi) * [ 1/2 - 62/4 + 15 ] = sqrt(pi) * [ 1/2 - 15.5 + 15 ] = 0 !!
    # J(1/2) = 0 EXACTLY! That kills the ln(z_coeff l_0) divergence in the Box term!!
    # Now compute the finite coefficient of z^2 = -omega^2 l_0^2:
    # coeff_z2 = 24 * PREFAC_BD4 * (1/16) * (24/pi)^(1/2) * (1/4) * J'(1/2)
    # Since PREFAC_BD4 = 4/sqrt(6) and (24/pi)^(1/2) = 2 sqrt(6) / sqrt(pi):
    # PREFAC_BD4 * (24/pi)^(1/2) = (4/sqrt(6)) * (2 sqrt(6)/sqrt(pi)) = 8 / sqrt(pi)
    # Wait: 24 * (1/16) * (1/4) = 24/64 = 3/8
    # So coeff_z2 = (3/8) * (8/sqrt(pi)) * J'(1/2) = (3 / sqrt(pi)) * J'(1/2) !
    coeff_box_exact = (3.0 / math.sqrt(math.pi)) * jp_phalf

    # Now compute the O(z^4) = O(l_0^2 Box^2) coefficient!
    # In K_1(z)/z: the z^4 term is:
    #   (z^4 / (4! * 2^5)) ... let's extract it directly from Bessel series:
    #   K_1(z) = (1/z) + (1/2) sum_{m=0}^inf (z/2)^(2m+1) / (m! (m+1)!) * [2 ln(z/2) - psi(m+1) - psi(m+2)]
    # Check m=0: (z/4) * [2 ln(z/2) + 2 gamma - 1] = (z/2) [ln(z/2) + gamma - 1/2]. MATCHES!
    # Check m=1: (z^3/32) * [2 ln(z/2) + 2 gamma - 5/2] = (z^3/16) [ln(z/2) + gamma - 5/4]. MATCHES!
    # Check m=2: (1/2) * (z/2)^5 / (2! 3!) * [2 ln(z/2) - psi(3) - psi(4)]
    #            = (z^5 / 768) * [2 ln(z/2) + 2 gamma - 3/2 - 11/6]
    #            = (z^5 / 384) * [ln(z/2) + gamma - 5/3]
    # Therefore in K_1(z)/z, the m=2 term is (z^4 / 384) * [ln(z/2) + gamma - 5/3].
    j_1 = J(1.0)
    jp_1 = J_prime(1.0)
    # Wait: z^4 = omega^4 l_0^4 * (24/pi) * u^1
    # Check J(1) = sum_{k=0}^3 COEFF_U[k] * (k+1)! = 1*1 - 9*2 + 8*6 - (4/3)*24 = 1 - 18 + 48 - 32 = -1 !
    # AHA!! J(1) is NON-ZERO (= -1)!!
    # That means the O(l_0^2 Box^2) term in the bare local BD4 operator has a LOGARITHMIC factor ln(l_0 * |p|)!
    # Let's compute both the log coefficient and the finite coefficient of l_0^2 Box^2!
    c1_log = PREFAC_BD4 * 24.0 * (1.0 / 384.0) * (24.0 / math.pi) * J(1.0)
    c1_fin = PREFAC_BD4 * 24.0 * (1.0 / 384.0) * (24.0 / math.pi) * (
        (0.25 * math.log(24.0 / math.pi) + gamma_EM - 5.0 / 3.0) * J(1.0) + 0.25 * J_prime(1.0)
    )
    # Also compute the O(l_0^2 Box^2) coefficient for the non-local / smeared operator Box_epsilon
    # where l_k = epsilon^(-1/4) l_0 => l_0^2 is replaced by l_k^2 = epsilon^(-1/2) l_0^2!

    # Check K_1(z)/z series at m=2 numerically
    k1_err_2 = k1_num - (k1_asy + k1_z2_expected)
    k1_z4_expected = (z_test**4 / 384.0) * (math.log(z_test / 2.0) + gamma_EM - 5.0 / 3.0)

    # Check exact value of J'(1/2):
    # psi(3/2) - psi(1/2) = 2, so psi(3/2) = 2 - gamma - 2 ln 2
    # All gamma and ln 2 terms cancel because J(1/2) = 0!
    # So J'(1/2) = sqrt(pi) * [ (1/2)(2) - (27/4)(2+2/3) + (15)(2+2/3+2/5) - (35/4)(2+2/3+2/5+2/7) ]
    # Let's compute it in exact arithmetic:
    jp_half_exact_over_sqrtpi = (
        0.5 * (2.0)
        - 6.75 * (2.0 + 2.0/3.0)
        + 15.0 * (2.0 + 2.0/3.0 + 2.0/5.0)
        - 8.75 * (2.0 + 2.0/3.0 + 2.0/5.0 + 2.0/7.0)
    )
    # Notice: 3 * jp_half_exact_over_sqrtpi should be -1.0 (since z^2 = -omega^2 = -Box)!
    # Wait: let's check what 3 * jp_half_exact_over_sqrtpi equals!
    check_box = 3.0 * jp_half_exact_over_sqrtpi

    return {
        "k1_z2_series_ratio": float(z2_ratio),
        "k1_z4_error_check": float(k1_err_2 / k1_z4_expected) if abs(k1_z4_expected) > 0 else None,
        "J_minus_half_div_coeff": float(j_mhalf),
        "J_0": float(J(0.0)),
        "J_prime_0": float(J_prime(0.0)),
        "const_term_minus1_plus_3Jp0": float(term_0),
        "J_half": float(j_phalf),
        "J_prime_half": float(jp_phalf),
        "J_prime_half_over_sqrtpi": float(jp_half_exact_over_sqrtpi),
        "coeff_z2_raw": float(coeff_box_exact),
        "coeff_box_minus_z2": float(-coeff_box_exact),
        "J_1": float(j_1),
        "J_prime_1": float(jp_1),
        "c1_Box2_log_coeff": float(c1_log),
        "c1_Box2_finite_coeff": float(c1_fin),
        "c1_Box2_log_coeff_exact_formula": "-(sqrt(6)/pi) * (1/1) = -sqrt(6)/pi",
        "c1_Box2_log_check": float(-math.sqrt(6.0) / math.pi),
    }

# ---------------------------------------------------------------------------
# 3. Induced higher-curvature effective action alpha_{R^2} & Starobinsky comparison
# ---------------------------------------------------------------------------
def starobinsky_comparison(c1_fin, c1_log):
    """
    Compare the causal-set induced alpha_{R^2} against Starobinsky inflation!

    From S_BD4[C; l_0] = (1 / 16 pi G_0) int d^4x sqrt(-g) [ R + alpha_eff l_0^2 R^2 + ... ]
    When written in the standard quadratic gravity convention:
      S_eff = int d^4x sqrt(-g) [ (M_P^2 / 2) R + alpha_R2 R^2 + alpha_C2 C^2 ]
    with M_P^2 = 1 / (8 pi G_0), the dimensionless coefficient alpha_R2 is:
      alpha_R2 = (M_P^2 * l_0^2 / 2) * c_R2_geom = (1 / (16 pi)) * (l_0 / l_P)^2 * c_R2_geom
    Wait: in Planck units (l_P = sqrt(8 pi G_0) or sqrt(G_0)):
      Starobinsky inflation requires V = (3/4) M^2 M_P^2 (1 - e^{-sqrt(2/3) phi/M_P})^2,
      corresponding to S = int d^4x sqrt(-g) [ (M_P^2 / 2) (R + R^2 / (6 M^2)) ]
      = int d^4x sqrt(-g) [ (M_P^2 / 2) R + alpha_R2 R^2 ]
      where alpha_R2 = M_P^2 / (12 M^2).
      From Planck 2018: A_s = (1 / (24 pi^2)) * (M / M_P)^2 * N_*^2  (wait: check exact factor!).
      Let's derive A_s for Starobinsky:
        epsilon = 3 / (4 N^2),  V / M_P^4 = (3/4) (M / M_P)^2
        A_s = V / (24 pi^2 epsilon M_P^4) = [(3/4) (M/M_P)^2] / [24 pi^2 * 3/(4 N^2)] = (M/M_P)^2 * N^2 / (24 pi^2).
      So with A_s = 2.10e-9 and N_* = 55:
        (M / M_P)^2 = 24 * pi^2 * 2.10e-9 / 55^2
        M / M_P = sqrt(...) ~ 1.28e-5
        alpha_R2 = M_P^2 / (12 M^2) ~ 5.1e8 (~ 10^9)!
    """
    A_s = 2.10e-9
    N_star = 55.0
    M_over_MP_sq = 24.0 * math.pi**2 * A_s / (N_star**2)
    M_over_MP = math.sqrt(M_over_MP_sq)
    alpha_R2_starobinsky = 1.0 / (12.0 * M_over_MP_sq)

    # What does BD4 predict?
    # Case A: Planckian discreteness scale l_0 = l_P (G_0 = l_0^2 / (8 pi), i.e., M_P l_0 = 1)
    #   alpha_R2(BD4, l_0 = l_P) = (1/2) * c_R2_geom  ~ O(0.1 - 1)
    # Case B: Mesoscopic non-locality scale l_k = epsilon^(-1/4) l_0 (Belenchia-Benincasa-Liberati 2015)
    #   alpha_R2(BD4, l_k) = (1/2) * (l_k / l_P)^2 * c_R2_geom
    #   To hit Starobinsky alpha_R2 ~ 5.1e8 requires l_k / l_P ~ sqrt(2 * alpha_R2 / |c_R2|) ~ 3e4 - 1e5,
    #   i.e., an unexplained mesoscopic hierarchy epsilon ~ (l_P / l_k)^4 ~ 10^(-18) - 10^(-20)!
    c_R2_geom = abs(c1_fin)  # geometric O(1) coefficient from the l_0^2 Box^2 / R^2 term
    alpha_bd4_planck = 0.5 * c_R2_geom
    # Required l_k / l_P to match Starobinsky:
    lk_over_lp_needed = math.sqrt(2.0 * alpha_R2_starobinsky / max(c_R2_geom, 1e-12))
    epsilon_needed = (1.0 / lk_over_lp_needed) ** 4

    # Also check one-loop matter/graviton log-running contribution:
    # Even with log running, c_log * ln(M_P / H) ~ 0.1 * 12 ~ O(1), NOT 10^9!
    alpha_log_H = abs(c1_log) * math.log(1.0 / M_over_MP)

    return {
        "starobinsky_As": A_s,
        "starobinsky_N_star": N_star,
        "starobinsky_M_over_MP": float(M_over_MP),
        "starobinsky_alpha_R2": float(alpha_R2_starobinsky),
        "bd4_c1_fin_O1": float(c1_fin),
        "bd4_c1_log_O1": float(c1_log),
        "bd4_alpha_R2_at_l0_eq_lP": float(alpha_bd4_planck),
        "bd4_alpha_R2_with_log_MP_over_M": float(alpha_bd4_planck + alpha_log_H),
        "hierarchy_gap_orders_of_magnitude": float(math.log10(alpha_R2_starobinsky / max(alpha_bd4_planck, 1e-30))),
        "required_lk_over_lP_for_starobinsky": float(lk_over_lp_needed),
        "required_epsilon_smearing_for_starobinsky": float(epsilon_needed),
    }

def main():
    moments = compute_bd4_moments()
    box_check = verify_box_normalization()
    staro = starobinsky_comparison(box_check["c1_Box2_finite_coeff"], box_check["c1_Box2_log_coeff"])

    out = {
        "bd4_coefficients": ALPHA_BD4.tolist(),
        "bd4_prefactor": PREFAC_BD4,
        "moments": moments,
        "box_expansion_verification": box_check,
        "starobinsky_hierarchy_test": staro,
    }

    with open("bd4_analytic_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== BD4 Analytic Expansion Verification ===")
    print(f"J(0) = {box_check['J_0']:.12f}  (exact: 0)")
    print(f"J'(0) = {box_check['J_prime_0']:.12f}  (exact: 1/3 = {1/3:.12f})")
    print(f"O(l0^-2) constant term (-1 + 3 J'(0)) = {box_check['const_term_minus1_plus_3Jp0']:.12e}  (exact: 0)")
    print(f"J(1/2) = {box_check['J_half']:.12e}  (exact: 0, kills ln div in Box term)")
    print(f"J'(1/2)/sqrt(pi) = {box_check['J_prime_half_over_sqrtpi']:.12f}  (exact: -1/3 => coeff of -z^2 = Box is +1.0!)")
    print(f"Box coeff (-coeff_z2) = {box_check['coeff_box_minus_z2']:.12f}  (exact: +1.0)")
    print(f"J(1) = {box_check['J_1']:.12f}  (exact: -1 => NON-ZERO log div in l0^2 Box^2!)")
    print(f"c1_Box2_log = {box_check['c1_Box2_log_coeff']:.8f}  (exact: -sqrt(6)/pi = {box_check['c1_Box2_log_check']:.8f})")
    print(f"c1_Box2_fin = {box_check['c1_Box2_finite_coeff']:.8f}")
    print(f"K1(z)/z check (z^2 ratio) = {box_check['k1_z2_series_ratio']:.8f}")
    print(f"K1(z)/z check (z^4 ratio) = {box_check['k1_z4_error_check']:.8f}")
    print()
    print("=== Starobinsky Hierarchy Test ===")
    print(f"M/M_P = {staro['starobinsky_M_over_MP']:.4e}")
    print(f"alpha_R2 (Starobinsky) = {staro['starobinsky_alpha_R2']:.4e}")
    print(f"alpha_R2 (BD4, l0=l_P) = {staro['bd4_alpha_R2_at_l0_eq_lP']:.4e}")
    print(f"Hierarchy gap (log10)  = {staro['hierarchy_gap_orders_of_magnitude']:.2f} orders of magnitude")
    print(f"Required l_k / l_P     = {staro['required_lk_over_lP_for_starobinsky']:.3e}")
    print(f"Required epsilon       = {staro['required_epsilon_smearing_for_starobinsky']:.3e}")

if __name__ == "__main__":
    main()
