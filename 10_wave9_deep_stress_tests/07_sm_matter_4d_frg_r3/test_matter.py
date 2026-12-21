import numpy as np
from scipy.optimize import root
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# 4D f(R) FRG FLOW EQUATION ON S^4 (Codello-Percacci-Rahmede 2009, arXiv:0805.2909)
# Type-I Litim optimized cutoff, gauge beta=1, alpha=1 (Feynman-de Donder)
# ==============================================================================
# Action: Gamma_k = int d^4x sqrt(g) F_k(R) + S_gf + S_gh + S_matter
# Dimensionless: r = R/k^2, f(r) = k^{-4} F_k(k^2 r)
#
# In Einstein-Hilbert + R^2 + R^3 parameterization:
#   f(r) = (1/(16 pi g)) * (2*lambda - r) + u2 * r^2 + u3 * r^3
#        = g0 + g1*r + g2*r^2 + g3*r^3
# where:
#   g0 = lambda / (8 pi g),  g1 = -1 / (16 pi g),  g2 = u2,  g3 = u3
# (Equivalently, lambda_2 = 16 pi g * u2, lambda_3 = 16 pi g * u3 if factored
#  inside 1/(16 pi g); sign of lambda_3 is identical since g > 0!)
#
# Flow equation:
#   dt f(r) + 4 f(r) - 2 r f'(r) = (1 / (16 pi^2)) * [ T_grav(r) + T_matter(r) ]
# where (for each trace, including 1/2 from 1/2 STr):
#   T = sum_i s_i * (1/(1 + m_i^2)) * [ (1/2) b0 + b2 r + b4 r^2 ]
#     + (anomalous dimension eta terms when included in R_k)
#
# Let's include the EXACT anomalous dimension (1 - eta/6) / (1 - eta/4) / ...
# from CPR 2009 Eq. (27):
#   Actually, in the full f(R) flow (CPR 2009 Eq. (27), Machado-Saueressig 2008 Eq. (32)):
#   In the regulator R_k = Z_k * (k^2 - z) * theta(k^2 - z), where Z_k = -f'(r) for TT/scalar:
#     dt R_k / (Gamma^(2) + R_k) has numerator [2 - dt f'(r)/f'(r)] or [2 + 2 f''(r) r / f'(r)]!
#   Let's write BOTH the exact CPR 2009 Eq. (27) (one-loop improved with dt f', dt f'')
#   AND the pure one-loop/RG-improved form (constant eta_N) and compare!

def make_poly_coeffs_from_params(g, lam, g2, g3):
    """Return [g0, g1, g2, g3] from (g, lam, g2, g3)."""
    g0 = lam / (8.0 * np.pi * g)
    g1 = -1.0 / (16.0 * np.pi * g)
    return np.array([g0, g1, g2, g3], dtype=float)

def params_from_poly_coeffs(coeffs):
    """Return (g, lam, g2, g3) from [g0, g1, g2, g3]."""
    g0, g1, g2, g3 = coeffs
    g = -1.0 / (16.0 * np.pi * g1)
    lam = -g0 / (2.0 * g1)
    return g, lam, g2, g3

# ==============================================================================
# MATTER TRACES (EXACT S^4 SEELEY-DEWITT COEFFICIENTS)
# ==============================================================================
def matter_trace_taylor(r_order, N_S, N_D, N_V, scheme="type2"):
    """
    Returns polynomial coefficients [c0, c1, c2, c3] of T_matter(r)
    entering dt f + 4 f - 2 r f' = (1/(16 pi^2)) * [T_grav + T_matter].
    Note: T_matter includes the factor of 1/2 from (1/2) STr and the factor of 2
          from dt R_k = 2 k^2 theta(k^2 - z) for bosons, and factor 1 for Dirac.
    """
    c = np.zeros(r_order + 1, dtype=float)
    if scheme == "type2":
        # Type-II: cutoff on full covariant operators Delta_0=-nabla^2, Delta_D=-nabla^2+R/4, Delta_1=-nabla^2+R/4
        # Exact S^4 Seeley-DeWitt coefficients verified in check_hk.py:
        #   Scalar:  b0=1, b2=1/6,  b4=29/2160
        #   Dirac:   b0=4, b2=-1/3, b4=11/2160   (with Grassmann minus sign)
        #   Vector:  b0=4, b2=-1/3, b4=-1/540   minus 2 scalar ghosts (b0=1, b2=1/6, b4=29/2160)
        #            => net b0=2, b2=-2/3, b4=-62/2160
        c[0] = 0.5 * (N_S - 4.0 * N_D + 2.0 * N_V)
        if r_order >= 1:
            c[1] = (1.0 / 6.0) * (N_S + 2.0 * N_D - 4.0 * N_V)
        if r_order >= 2:
            c[2] = (1.0 / 2160.0) * (29.0 * N_S - 11.0 * N_D - 62.0 * N_V)
        # Higher terms vanish in pure Litim Type-II heat kernel expansion (Q_{-n} = 0)
    elif scheme == "type1":
        # Type-I: cutoff on -nabla^2 only, curvature endomorphism q_i r stays in denominator 1/(1+q_i r)
        # Scalar (q=0): b0=1, b2=1/6, b4=29/2160
        # Dirac (q=1/4): b0=4, b2=2/3, b4=101/2160 (with Grassmann minus sign)
        # Vector (q=1/4): b0=4, b2=2/3, b4=43/1080 minus 2 scalar ghosts (q=0)
        def add_rational_series(sign, b0, b2, b4, q):
            poly = [0.5 * b0, b2, b4]
            for n in range(r_order + 1):
                val = 0.0
                for k in range(min(n + 1, 3)):
                    val += poly[k] * ((-q) ** (n - k))
                c[n] += sign * val
        add_rational_series(+N_S, 1.0, 1.0/6.0, 29.0/2160.0, 0.0)
        add_rational_series(-N_D, 4.0, 2.0/3.0, 101.0/2160.0, 0.25)
        add_rational_series(+N_V, 4.0, 2.0/3.0, 43.0/1080.0, 0.25)
        add_rational_series(-2.0 * N_V, 1.0, 1.0/6.0, 29.0/2160.0, 0.0)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
    return c

# Quick printout of SM matter trace coefficients
for sc in ["type2", "type1"]:
    cm = matter_trace_taylor(3, 4, 22.5, 12, scheme=sc)
    print(f"SM matter trace ({sc}): c0={cm[0]:+.5f}, c1={cm[1]:+.5f}, c2={cm[2]:+.5f}, c3={cm[3]:+.5f}")
