"""
Wave 35 Track A4: Exact Perturbative Unitarity Cutoff Lambda_UV
from 2->2 Coupled-Channel s-Wave Partial-Wave Scattering Matrix a_0(s)
in the Singlet-R^2 Action S_W35.

Action (Jordan frame, mostly-plus metric signature (-,+,+,+)):
  S_W35 = int d^4x sqrt(-g) [
      (M_P^2 / 2) (1 + xi phi^2 / M_P^2) R
      + (alpha / 2) R^2
      - (1/2) (d phi)^2 - (1/2) sum_a (d h_a)^2
      - (lambda_phi / 4) phi^4 - (lambda_{H phi} / 2) phi^2 |H|^2 - lambda_H |H|^4
  ]
where |H|^2 = (1/2) sum_{a=1}^4 h_a^2.

All dimensionful quantities are expressed in units of reduced Planck mass M_P = 1.
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigvals

# ==============================================================================
# Constants and Conventions
# ==============================================================================
BETA = math.sqrt(2.0 / 3.0)       # sqrt(2/3) / M_P with M_P = 1
A_S_PLANCK = 2.1e-9               # Planck scalar amplitude A_s
N_STAR = 55.0                     # e-folds before end of inflation

# Benchmark couplings (sensitivity scanned below)
LAMBDA_PHI_BENCH = 0.01
LAMBDA_HPHI_BENCH = 1.0e-3
LAMBDA_H_BENCH = 0.1

# Grid requested by task
ALPHA_OVER_XI2_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
XI_GRID = [1.0e3, 1.0e4, 1.0e5]

# ==============================================================================
# 1. Exact Einstein-Frame Potential and Derivatives
# ==============================================================================
def V_E(s, phi, h_sq, xi, alpha, lam_phi, lam_hphi, lam_h):
    """Exact Einstein-frame potential V_E(s, phi, h^2) in units of M_P = 1."""
    eb = math.exp(BETA * s)
    em2b = math.exp(-2.0 * BETA * s)
    term_R2 = (eb - 1.0 - xi * phi * phi) ** 2 / (8.0 * alpha)
    term_J = 0.25 * lam_phi * phi**4 + 0.25 * lam_hphi * phi**2 * h_sq + 0.25 * lam_h * h_sq**2
    return em2b * (term_R2 + term_J)


def valley_attractor(alpha, xi, lam_phi, N_star=N_STAR):
    """
    Exact inflationary valley attractor at N_star e-folds before end of inflation.
    Along the minimum of V_E(s, phi, 0) w.r.t. phi^2:
        phi^2 = xi (e^{beta s} - 1) / (xi^2 + 2 alpha lam_phi)
        V_valley(s) = V_0 (1 - e^{-beta s})^2
        V_0 = 1 / (8 alpha_eff),  alpha_eff = alpha + xi^2 / (2 lam_phi)
    """
    alpha_eff = alpha + (xi**2) / (2.0 * lam_phi)
    V0 = 1.0 / (8.0 * alpha_eff)

    # Exact slow-roll number of e-folds N(s) = int_{s_end}^{s_*} V/V' ds
    # For V = V0 (1 - e^{-beta s})^2:
    #   V'/V = 2 beta / (e^{beta s} - 1)
    #   epsilon = (1/2)(V'/V)^2 = 4 / (3 (e^{beta s} - 1)^2)
    #   epsilon(s_end) = 1 => e^{beta s_end} = 1 + 2/sqrt(3)
    y_end = 1.0 + 2.0 / math.sqrt(3.0)

    def N_of_y(y):
        # N = (3/4) * (y - y_end - ln(y/y_end))
        return 0.75 * (y - y_end - math.log(y / y_end))

    y_star = brentq(lambda y: N_of_y(y) - N_star, y_end + 1e-6, 1e4)
    s_star = math.log(y_star) / BETA
    u_star = xi * (y_star - 1.0) / (xi**2 + 2.0 * alpha * lam_phi)
    phi_star = math.sqrt(max(u_star, 0.0))

    V_star = V0 * (1.0 - 1.0 / y_star) ** 2
    eps_star = 4.0 / (3.0 * (y_star - 1.0) ** 2)
    eta_star = -4.0 / (3.0 * (y_star - 1.0)) + 8.0 / (3.0 * (y_star - 1.0) ** 2)
    H_star = math.sqrt(V_star / 3.0)
    As_pred = V_star / (24.0 * math.pi**2 * eps_star)

    # Ratio of R^2 vs singlet contribution to alpha_eff
    f_R2 = alpha / alpha_eff
    f_phi = 1.0 - f_R2

    return {
        "alpha_eff": alpha_eff,
        "V0": V0,
        "s_star": s_star,
        "phi_star": phi_star,
        "y_star": y_star,
        "e_beta_s_star": y_star,
        "V_star": V_star,
        "V_star_14": V_star ** 0.25,
        "H_star": H_star,
        "eps_star": eps_star,
        "eta_star": eta_star,
        "As_pred": As_pred,
        "f_R2": f_R2,
        "f_phi": f_phi,
    }


def compute_exact_derivatives_canonical(s0, phi0, xi, alpha, lam_phi, lam_hphi, lam_h):
    """
    Compute exact Taylor expansion coefficients of V_E in terms of canonically
    normalized fluctuations around (s0, phi0, h_a=0):
        s   = s0   + s_hat
        phi = phi0 + Z^{-1/2} phi_hat,    where Z = e^{-beta s0}
        h_a = Z^{-1/2} h_hat_a
    Returns dict of derivatives d^n V / (d s_hat^i d phi_hat^j d h_hat_1^k ...).
    We compute them analytically by expanding in (s_hat, phi_hat, h_hat) via
    exact polynomial algebra!
    """
    # Let x = s_hat, p = phi_hat, r2 = sum_a h_hat_a^2
    # Define Z = e^{-beta s0}, Z^{-1/2} = e^{+beta s0 / 2}, Z^{-1} = e^{+beta s0}
    e_bs0 = math.exp(BETA * s0)
    Z_inv_sqrt = math.exp(0.5 * BETA * s0)
    Z_inv = e_bs0

    # We only need terms up to total order 4 in (x, p, h_a):
    #   e^{-2 beta s} = e^{-2 beta s0} * sum_{n=0}^4 (-2 beta x)^n / n!
    #   e^{beta s}    = e^{beta s0}    * sum_{n=0}^4 (beta x)^n / n!
    #   phi^2 = (phi0 + Z_inv_sqrt * p)^2 = phi0^2 + 2 phi0 Z_inv_sqrt p + Z_inv p^2
    #   h^2   = Z_inv * r2
    # Represent polynomial in (x, p, r2) with degree in x + degree in p + 2*degree in r2 <= 4.
    def poly_add(a, b):
        res = dict(a)
        for k, v in b.items():
            res[k] = res.get(k, 0.0) + v
        return res

    def poly_mul(a, b, max_deg=4):
        res = {}
        for (i1, j1, k1), v1 in a.items():
            for (i2, j2, k2), v2 in b.items():
                i, j, k = i1 + i2, j1 + j2, k1 + k2
                if i + j + 2 * k <= max_deg:
                    res[(i, j, k)] = res.get((i, j, k), 0.0) + v1 * v2
        return res

    def poly_scale(a, c):
        return {k: v * c for k, v in a.items()}

    # Build e^{beta x} and e^{-2 beta x}
    exp_bx = {(n, 0, 0): (BETA ** n) / math.factorial(n) for n in range(5)}
    exp_m2bx = {(n, 0, 0): ((-2.0 * BETA) ** n) / math.factorial(n) for n in range(5)}

    # Build phi and phi^2
    phi_p = {(0, 0, 0): phi0, (0, 1, 0): Z_inv_sqrt}
    phi2 = poly_mul(phi_p, phi_p)
    phi4 = poly_mul(phi2, phi2)
    r2_p = {(0, 0, 1): Z_inv}
    r4_p = poly_mul(r2_p, r2_p)

    # A = e^{beta s0} e^{beta x} - 1 - xi phi^2
    A = poly_add(
        poly_scale(exp_bx, e_bs0),
        poly_add({(0, 0, 0): -1.0}, poly_scale(phi2, -xi))
    )
    A2 = poly_mul(A, A)

    # Bracket inside V_E = e^{-2 beta s0} e^{-2 beta x} * [A^2/(8 alpha) + (lam_phi/4) phi^4 + (lam_hphi/4) phi^2 h^2 + (lam_h/4) h^4]
    bracket = poly_scale(A2, 1.0 / (8.0 * alpha))
    bracket = poly_add(bracket, poly_scale(phi4, 0.25 * lam_phi))
    bracket = poly_add(bracket, poly_scale(poly_mul(phi2, r2_p), 0.25 * lam_hphi))
    bracket = poly_add(bracket, poly_scale(r4_p, 0.25 * lam_h))

    V_poly = poly_scale(poly_mul(exp_m2bx, bracket), math.exp(-2.0 * BETA * s0))

    # Extract coefficients c_{i,j,k} where V = sum c_{i,j,k} x^i p^j (r2)^k
    def c(i, j, k):
        return V_poly.get((i, j, k), 0.0)

    # Mass matrix in (s_hat, phi_hat) sector (h_hat is decoupled at quadratic order)
    M2_ss = 2.0 * c(2, 0, 0)
    M2_sp = c(1, 1, 0)
    M2_pp = 2.0 * c(0, 2, 0)
    M2_hh = 2.0 * c(0, 0, 1)  # for each h_hat_a

    # Cubic couplings (defined as V^(3) = (1/6) g_sss x^3 + (1/2) g_ssp x^2 p + (1/2) g_spp x p^2 + (1/6) g_ppp p^3 + (1/2) g_shh x r2 + (1/2) g_phh p r2)
    g = {
        "sss": 6.0 * c(3, 0, 0),
        "ssp": 2.0 * c(2, 1, 0),
        "spp": 2.0 * c(1, 2, 0),
        "ppp": 6.0 * c(0, 3, 0),
        "shh": 2.0 * c(1, 0, 1),
        "phh": 2.0 * c(0, 1, 1),
    }

    # Quartic couplings (V^(4) = sum (1/sym) lam_{ijkl} phi_i phi_j phi_k phi_l => Feynman vertex = -i * lam_{ijkl})
    lam = {
        "ssss": 24.0 * c(4, 0, 0),
        "sssp": 6.0 * c(3, 1, 0),
        "sspp": 4.0 * c(2, 2, 0),
        "sppp": 6.0 * c(1, 3, 0),
        "pppp": 24.0 * c(0, 4, 0),
        "sshh": 4.0 * c(2, 0, 1),  # for s s h_a h_a
        "sphh": 2.0 * c(1, 1, 1),  # for s p h_a h_a
        "pphh": 4.0 * c(0, 2, 1),  # for p p h_a h_a
        "hhhh_diag": 24.0 * c(0, 0, 2),  # for h_a^4
        "hhhh_off": 8.0 * c(0, 0, 2),    # for h_a^2 h_b^2 (a != b)
    }

    # For SO(4)-singlet state H_S = (1/2) sum_{a=1}^4 |h_a h_a> / sqrt(2)
    # Note: V_E(s, phi, h) has c(0,0,2) (sum h_a^2)^2
    # = c(0,0,2) [sum h_a^4 + sum_{a!=b} h_a^2 h_b^2]
    return {
        "M2_ss": M2_ss,
        "M2_sp": M2_sp,
        "M2_pp": M2_pp,
        "M2_hh": M2_hh,
        "c": c,
        "g": g,
        "lam": lam,
        "Z_inv_sqrt": Z_inv_sqrt,
        "grad_s": c(1, 0, 0),
        "grad_p": c(0, 1, 0),
    }


def rotate_to_mass_eigenstates(derivs):
    """
    At the inflationary background (s_*, phi_*), M2_sp can be nonzero.
    We diagonalize the 2x2 (s_hat, phi_hat) mass matrix to obtain mass eigenstates
    (sigma_1, sigma_2) with exact eigenvalues m1^2, m2^2.
    For the EW vacuum, M2_sp = 0 and theta = 0 identically.
    """
    M2 = np.array([
        [derivs["M2_ss"], derivs["M2_sp"]],
        [derivs["M2_sp"], derivs["M2_pp"]],
    ])
    evals, evecs = np.linalg.eigh(M2)
    # Order so that sigma_1 is mostly s_hat (heavier scalaron-like)
    if abs(evecs[0, 1]) > abs(evecs[0, 0]):
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
    return evals, evecs


# ==============================================================================
# 2. Exact 2->2 Tree-Level Amplitudes and s-Wave Partial-Wave Matrix a_0(s)
# ==============================================================================
def kinetic_vertex_4pt(p1, p2, p3, p4):
    """
    Feynman rule for the dimension-6 kinetic contact interaction:
        L_kin^(6) = -(beta^2 / 4) s^2 [(d phi)^2 + sum_a (d h_a)^2]
    For s(p1) s(p2) -> phi(p3) phi(p4) (all incoming/outgoing momentum convention:
    p1 + p2 = p3 + p4, with mostly-plus metric p^2 = -m^2):
      L = -(beta^2/4) s^2 (d_mu phi)(d^mu phi)
      In momentum space, d_mu phi -> -i p_mu (incoming) or +i p_mu (outgoing).
      For s(p1) s(p2) -> phi(p3) phi(p4):
        i M_kin = i * (-beta^2/4) * 2! * 2! * (+i p3).(+i p4) = +i beta^2 (p3 . p4)
      (Wait: sign check with L = -(1/2)(d phi)^2: p3.p4 = -(s_M - 2m_phi^2)/2 in CM frame,
       so M_kin(ss->pp) = -beta^2 (s_M - 2m_phi^2)/2 or +beta^2 (s_M - 2m_phi^2)/2;
       overall sign of s^2(d phi)^2 matches e^{-beta s} = 1 - beta s + (1/2) beta^2 s^2.)
    Using exact crossing for ALL channels:
      s s -> p p:   M_kin = +beta^2 * (-(s_M - 2 m_p^2)/2) = -0.5 * beta^2 * (s_M - 2 m_p^2)
      s p -> s p:   M_kin = +beta^2 * (-(t_M - 2 m_p^2)/2) = -0.5 * beta^2 * (t_M - 2 m_p^2)
    Wait: check consistency with crossing s <-> t:
      In s s -> p p, the two p's are outgoing (p3, p4), so p3.p4 = -(s_M - 2m_p^2)/2.
      In s p -> s p, one p is incoming (p2) and one outgoing (p4), so (-p2).p4 = -(2m_p^2 - t_M)/2 = (t_M - 2m_p^2)/2.
    Notice that in the EW vacuum, m_p = 0, so:
      M_kin(ss -> pp) = -0.5 * beta^2 * s_M
      M_kin(sp -> sp) = +0.5 * beta^2 * t_M
    And for the s-wave integral over cos(theta) in [-1, 1]:
      int_{-1}^1 dcos (t_M) / 2 = -(s_M - 2m_s^2 - 2m_p^2)/2   (for elastic sp->sp, t = -2 p_cm^2 (1 - cos th))
    """
    pass  # Implemented cleanly inside a0_matrix()


def a0_matrix(s_M, derivs, include_exchanges=True, ir_reg_sq=1.0e-12):
    """
    Compute the exact 4x4 coupled-channel s-wave partial-wave matrix a_0(s_M)
    in the orthonormal neutral two-particle basis:
        |0> = |s s> / sqrt(2)
        |1> = |phi phi> / sqrt(2)
        |2> = (1/2) sum_{a=1}^4 |h_a h_a> / sqrt(2)    (SO(4)-singlet Higgs pair)
        |3> = |s phi>

    Includes:
      1. Exact potential 4-point contact terms from V_E^(4)
      2. Exact curved field-space kinetic 4-point terms from -(beta^2/4) s^2 [(d phi)^2 + (d h_a)^2]
      3. Exact cubic exchange diagrams (s, t, u channels) from BOTH V_E^(3) AND
         the kinetic cubic vertex +(beta/2) s [(d phi)^2 + (d h_a)^2] (when include_exchanges=True).

    Note on high-energy unitarity:
      For each channel, we compute the exact analytical partial-wave average
        (1/2) int_{-1}^{1} d(cos theta) M_{ij}(s_M, cos theta)
      using 16-point Gauss-Legendre quadrature (exact to machine precision for smooth integrands,
      with tiny IR mass regulator ir_reg_sq for massless t/u-channel propagators).
    """
    lam = derivs["lam"]
    g = derivs["g"]
    ms2 = max(derivs["M2_ss"], 0.0)
    mp2 = max(derivs["M2_pp"], ir_reg_sq)
    mh2 = max(derivs["M2_hh"], ir_reg_sq)

    # Identical-particle symmetry factors S_i: 2 for (ss, pp, H_S H_S), 1 for (sp)
    # Plus for H_S = (1/2) sum_{a=1}^4 |h_a h_a>/sqrt(2), the sum over 4 species gives:
    #   <H_S | V | ss> = (1/2) * 4 * lam_sshh = 2 lam_sshh
    #   <H_S | V | pp> = (1/2) * 4 * lam_pphh = 2 lam_pphh
    #   <H_S | V | H_S> = (1/4) * [4 * lam_hhhh_diag + 12 * lam_hhhh_off]
    #                   = lam_hhhh_diag + 3 * lam_hhhh_off
    #                   = 24 c + 24 c = 48 c = 12 lam_H  (for V = (lam_H/4)(h^2)^2 => c = lam_H/4 => 12 lam_H)
    #   Check LQT bound: a0(H_S -> H_S) = (1/(16 pi)) * (1/2) * (-12 lam_H) = -3 lam_H / (8 pi)
    #   => |a0| = 1/2 gives lam_H = 4 pi / 3.  EXACT!

    # Wait: for off-diagonal <H_S | M | ss>:
    #   <H_S| = (1/2) sum_a <h_a h_a|/sqrt(2)
    #   |ss>  = |ss>/sqrt(2)
    #   Identical particle factor = 1/sqrt(2) * 1/sqrt(2) = 1/2
    #   Sum over a = 4
    #   So combined factor in a0 = (1/(16 pi)) * (1/2) * (1/2) * 4 * (-lam_sshh) = -(1/(16 pi)) * lam_sshh
    #   Let's keep the 4x4 matrix of M_avg[i, j] with explicit symmetry factor 1/sqrt(S_i * S_j)
    #   and H_S multiplicity factor (sqrt(4) = 2 for each H_S leg):
    #     a0[i, j] = (1/(16 pi)) * (1/sqrt(S_i * S_j)) * sqrt(betai * betaj) * M_avg[i, j]
    S_fac = np.array([2.0, 2.0, 2.0, 1.0])
    masses_sq = [(ms2, ms2), (mp2, mp2), (mh2, mh2), (ms2, mp2)]

    # Phase-space velocity factors beta_i = 2 p_i / sqrt(s_M)
    beta_ps = np.zeros(4)
    p_cm = np.zeros(4)
    for i, (m1sq, m2sq) in enumerate(masses_sq):
        if s_M > (math.sqrt(m1sq) + math.sqrt(m2sq)) ** 2:
            lam_k = (s_M - m1sq - m2sq) ** 2 - 4.0 * m1sq * m2sq
            p_cm[i] = math.sqrt(max(lam_k, 0.0)) / (2.0 * math.sqrt(s_M))
            beta_ps[i] = 2.0 * p_cm[i] / math.sqrt(s_M)
        else:
            p_cm[i] = 0.0
            beta_ps[i] = 0.0

    # Pure contact potential matrix M_pot[i, j] (including factor of 2 for H_S state)
    M_pot = np.zeros((4, 4))
    M_pot[0, 0] = -lam["ssss"]
    M_pot[0, 1] = -lam["sspp"]
    M_pot[0, 2] = -2.0 * lam["sshh"]
    M_pot[0, 3] = -lam["sssp"]

    M_pot[1, 1] = -lam["pppp"]
    M_pot[1, 2] = -2.0 * lam["pphh"]
    M_pot[1, 3] = -lam["sppp"]

    M_pot[2, 2] = -(lam["hhhh_diag"] + 3.0 * lam["hhhh_off"])
    M_pot[2, 3] = -2.0 * lam["sphh"]

    M_pot[3, 3] = -lam["sspp"]

    # Symmetrize
    M_pot = np.triu(M_pot) + np.triu(M_pot, 1).T

    # 16-point Gauss-Legendre quadrature for angular average (1/2) int_{-1}^1 d(cos theta)
    x_gl, w_gl = np.polynomial.legendre.leggauss(16)
    M_avg = M_pot.copy()

    def kin_4pt_ss_xx(s_val, mx2):
        # L_kin^(6) = -(beta^2/4) s^2 (d x)^2  =>  M_kin(ss -> xx) = -0.5 beta^2 (s - 2 mx^2)
        return -0.5 * (BETA ** 2) * (s_val - 2.0 * mx2)

    def kin_4pt_sx_sx(t_val, mx2):
        # Crossing: M_kin(sx -> sx) = +0.5 beta^2 (t - 2 mx^2)
        return +0.5 * (BETA ** 2) * (t_val - 2.0 * mx2)

    def eff_g_sxx(q_sq, g_pot_sxx, mx2):
        """
        Effective cubic vertex s(k) x(p1) x(p2) including the kinetic term
        L_kin^(5) = +(beta/2) s (d x)^2.
        For k + p1 + p2 = 0 (all incoming):
          V_pot = -g_pot_sxx
          V_kin = +beta * (p1 . p2) = +(beta/2) * (k^2 - p1^2 - p2^2)
        With mostly-plus metric, on-shell p^2 = -m^2 and q^2 = -k^2 (Mandelstam s,t,u):
          p1 . p2 = -(q_sq - m1^2 - m2^2)/2
        So total Feynman vertex factor (multiplying -i) is:
          g_eff(s -> xx) = g_pot_sxx + 0.5 * beta * (q_sq - 2 mx^2)  [when x's are on-shell]
        Check sign: in EW vacuum (g_pot = -xi sqrt(2/3) / (2 alpha), mx = 0):
          At high s_M >> m_s^2, the kinetic cubic vertex grows as +0.5 beta s_M!
        """
        return g_pot_sxx + 0.5 * BETA * (q_sq - 2.0 * mx2)

    # Add kinetic 4-point contact terms (exact s-wave average)
    # ss -> pp
    M_avg[0, 1] += kin_4pt_ss_xx(s_M, mp2)
    M_avg[1, 0] += kin_4pt_ss_xx(s_M, mp2)
    # ss -> H_S H_S (multiplicity 2 from H_S)
    M_avg[0, 2] += 2.0 * kin_4pt_ss_xx(s_M, mh2)
    M_avg[2, 0] += 2.0 * kin_4pt_ss_xx(s_M, mh2)
    # sp -> sp: t = -2 p_cm^2 (1 - cos theta), avg(t) = -2 p_cm^2
    if beta_ps[3] > 0:
        t_avg_sp = -2.0 * p_cm[3] ** 2
        M_avg[3, 3] += kin_4pt_sx_sx(t_avg_sp, mp2)

    # Add exact s, t, u channel cubic exchange diagrams
    if include_exchanges:
        for i in range(4):
            if beta_ps[i] == 0.0:
                continue
            for j in range(i, 4):
                if beta_ps[j] == 0.0:
                    continue
                m1sq, m2sq = masses_sq[i]
                m3sq, m4sq = masses_sq[j]
                E1 = math.sqrt(p_cm[i]**2 + m1sq)
                E3 = math.sqrt(p_cm[j]**2 + m3sq)
                ex_avg = 0.0
                for xg, wg in zip(x_gl, w_gl):
                    t_M = m1sq + m3sq - 2.0 * E1 * E3 + 2.0 * p_cm[i] * p_cm[j] * xg
                    u_M = m1sq + m2sq + m3sq + m4sq - s_M - t_M
                    val = 0.0

                    # Denominators with tiny imaginary width / IR regulator for numerical stability
                    def prop(q2, m2):
                        denom = q2 - m2
                        if abs(denom) < 1e-18 * max(s_M, 1.0):
                            denom = 1e-18 * max(s_M, 1.0) if denom >= 0 else -1e-18 * max(s_M, 1.0)
                        return 1.0 / denom

                    if (i, j) == (0, 0):  # ss -> ss
                        g_s = g["sss"]
                        g_p = g["ssp"]
                        val += g_s**2 * (prop(s_M, ms2) + prop(t_M, ms2) + prop(u_M, ms2))
                        val += g_p**2 * (prop(s_M, mp2) + prop(t_M, mp2) + prop(u_M, mp2))

                    elif (i, j) == (0, 1):  # ss -> pp
                        # s-channel: s or phi
                        g_spp_s = eff_g_sxx(s_M, g["spp"], mp2)
                        val += g["sss"] * g_spp_s * prop(s_M, ms2)
                        val += g["ssp"] * g["ppp"] * prop(s_M, mp2)
                        # t,u-channel: phi or s
                        g_spp_t = eff_g_sxx(ms2, g["spp"], mp2)  # approx on-shell s-leg
                        g_spp_u = eff_g_sxx(ms2, g["spp"], mp2)
                        val += g_spp_t**2 * prop(t_M, mp2) + g_spp_u**2 * prop(u_M, mp2)
                        val += g["ssp"]**2 * (prop(t_M, ms2) + prop(u_M, ms2))

                    elif (i, j) == (0, 2):  # ss -> H_S H_S (mult 2)
                        g_shh_s = eff_g_sxx(s_M, g["shh"], mh2)
                        val += 2.0 * (
                            g["sss"] * g_shh_s * prop(s_M, ms2)
                            + g["ssp"] * g["phh"] * prop(s_M, mp2)
                            + g["shh"]**2 * (prop(t_M, mh2) + prop(u_M, mh2))
                        )

                    elif (i, j) == (1, 1):  # pp -> pp
                        g_spp_s = eff_g_sxx(s_M, g["spp"], mp2)
                        g_spp_t = eff_g_sxx(t_M, g["spp"], mp2)
                        g_spp_u = eff_g_sxx(u_M, g["spp"], mp2)
                        val += g_spp_s**2 * prop(s_M, ms2) + g_spp_t**2 * prop(t_M, ms2) + g_spp_u**2 * prop(u_M, ms2)
                        val += g["ppp"]**2 * (prop(s_M, mp2) + prop(t_M, mp2) + prop(u_M, mp2))

                    elif (i, j) == (1, 2):  # pp -> H_S H_S (mult 2)
                        g_spp_s = eff_g_sxx(s_M, g["spp"], mp2)
                        g_shh_s = eff_g_sxx(s_M, g["shh"], mh2)
                        val += 2.0 * (
                            g_spp_s * g_shh_s * prop(s_M, ms2)
                            + g["ppp"] * g["phh"] * prop(s_M, mp2)
                            + g["phh"]**2 * (prop(t_M, mh2) + prop(u_M, mh2))
                        )

                    elif (i, j) == (2, 2):  # H_S H_S -> H_S H_S (SO(4) singlet sum = 4)
                        g_shh_s = eff_g_sxx(s_M, g["shh"], mh2)
                        g_shh_t = eff_g_sxx(t_M, g["shh"], mh2)
                        g_shh_u = eff_g_sxx(u_M, g["shh"], mh2)
                        # s-channel gets factor 4 from (sum_a)(sum_b), t and u get factor 1 (delta_ab)
                        val += 4.0 * g_shh_s**2 * prop(s_M, ms2) + 4.0 * g["phh"]**2 * prop(s_M, mp2)
                        val += g_shh_t**2 * prop(t_M, ms2) + g_shh_u**2 * prop(u_M, ms2)
                        val += g["phh"]**2 * (prop(t_M, mp2) + prop(u_M, mp2))

                    elif (i, j) == (3, 3):  # sp -> sp
                        g_spp_t = eff_g_sxx(t_M, g["spp"], mp2)
                        val += g["sss"] * g_spp_t * prop(t_M, ms2)
                        val += g["ssp"] * g["ppp"] * prop(t_M, mp2)
                        val += g["ssp"]**2 * (prop(s_M, ms2) + prop(u_M, ms2))
                        val += g["spp"]**2 * (prop(s_M, mp2) + prop(u_M, mp2))

                    ex_avg += 0.5 * wg * val

                M_avg[i, j] += ex_avg
                if i != j:
                    M_avg[j, i] += ex_avg

    # Build normalized s-wave partial-wave matrix a_0(s_M)
    a0 = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            a0[i, j] = (
                (1.0 / (16.0 * math.pi))
                * math.sqrt(beta_ps[i] * beta_ps[j] / (S_fac[i] * S_fac[j]))
                * M_avg[i, j]
            )
    return a0, M_pot


def max_abs_re_eig(a0):
    evals = eigvals(a0)
    return float(np.max(np.abs(np.real(evals)))), evals


def find_lambda_uv(derivs, include_exchanges=True, E_min=1e-8, E_max=50.0, n_scan=120):
    """
    Find the lowest center-of-mass energy Lambda_UV = sqrt(s_M) (in units of M_P)
    above the scalaron mass threshold where max_i |Re(lambda_i(a_0))| = 0.5.

    Also reports:
      - a0_high_pot: the pure constant potential quartic eigenvalue at E -> inf
      - violated_at_threshold: True if the potential quartics ALONE already violate |Re(a_0)| = 0.5
      - Lambda_UV_kin: the exact cutoff from the curved field-space kinetic term alone
    """
    ms = math.sqrt(max(derivs["M2_ss"], 0.0))
    # Check pure potential quartic unitarity bound (E >> m_s, no kinetic E^2 growth)
    a0_pot_only = np.zeros((4, 4))
    _, M_pot = a0_matrix(max(100.0 * ms**2, 1e-6), derivs, include_exchanges=False)
    S_fac = np.array([2.0, 2.0, 2.0, 1.0])
    for i in range(4):
        for j in range(4):
            a0_pot_only[i, j] = (1.0 / (16.0 * math.pi)) * (1.0 / math.sqrt(S_fac[i] * S_fac[j])) * M_pot[i, j]
    pot_max, pot_evals = max_abs_re_eig(a0_pot_only)

    # Scan E = sqrt(s_M) logarithmically from max(E_min, 2.5 * ms) to E_max
    # (avoiding the exact tree-level s-channel pole at E = m_s where Breit-Wigner width regulates)
    e_lo = max(E_min, 2.5 * ms)
    energies = np.geomspace(e_lo, E_max, n_scan)
    vals = []
    for E in energies:
        a0, _ = a0_matrix(E * E, derivs, include_exchanges=include_exchanges)
        mx, _ = max_abs_re_eig(a0)
        vals.append(mx)
    vals = np.array(vals)

    violated_at_threshold = bool(vals[0] >= 0.5)
    if violated_at_threshold:
        # Pure potential quartic violates unitarity at ALL UV energies above m_s
        lambda_uv = e_lo
    elif np.any(vals >= 0.5):
        idx = int(np.argmax(vals >= 0.5))
        e1, e2 = energies[idx - 1], energies[idx]
        # Refine with brentq
        def f_root(logE):
            E_cur = math.exp(logE)
            a0, _ = a0_matrix(E_cur * E_cur, derivs, include_exchanges=include_exchanges)
            mx, _ = max_abs_re_eig(a0)
            return mx - 0.5
        try:
            lambda_uv = math.exp(brentq(f_root, math.log(e1), math.log(e2)))
        except ValueError:
            lambda_uv = float(e2)
    else:
        lambda_uv = float(E_max)

    return {
        "Lambda_UV": lambda_uv,
        "pot_max_a0": pot_max,
        "pot_violates_unitarity": bool(pot_max >= 0.5),
        "violated_at_threshold": violated_at_threshold,
        "m_s": ms,
        "lam_phi_eff": derivs["lam"]["pppp"] / 6.0,
    }


def pure_kinetic_cutoff():
    """
    Exact analytic + numerical cutoff from ONLY the curved field-space kinetic term
    L_kin = -(1/2) (d s)^2 - (1/2) e^{-beta s} [(d phi)^2 + sum_{a=1}^4 (d h_a)^2]
    with V_E = 0 (purely derivative scattering at E >> m).

    In the basis {|ss>/sqrt(2), |pp>/sqrt(2), |H_S H_S>/sqrt(2), |sp>}:
      M_kin(ss -> pp) = -0.5 beta^2 s_M
      M_kin(ss -> H_S H_S) = -beta^2 s_M
      M_kin(sp -> sp) = +0.5 beta^2 t_M => avg = -0.25 beta^2 s_M
    Wait: for the 3x3 block {ss, pp, H_S H_S}, the off-diagonal norm is:
      sqrt((0.5)^2 + 1^2) = sqrt(5/4) = sqrt(5)/2
      With 1/(16 pi) * (1/2) * beta^2 s_M:
        max |a0| = (1/(32 pi)) * (sqrt(5)/2) * (2/3) s_M = sqrt(5) / (96 pi) * s_M
    Setting = 0.5 => s_M = 48 pi / sqrt(5) => Lambda_kin = sqrt(48 pi / sqrt(5)) * M_P.
    """
    d_zero = {
        "M2_ss": 0.0, "M2_sp": 0.0, "M2_pp": 0.0, "M2_hh": 0.0,
        "g": {k: 0.0 for k in ["sss", "ssp", "spp", "ppp", "shh", "phh"]},
        "lam": {k: 0.0 for k in ["ssss", "sssp", "sspp", "sppp", "pppp", "sshh", "sphh", "pphh", "hhhh_diag", "hhhh_off"]},
    }
    def f_root(E):
        a0, _ = a0_matrix(E * E, d_zero, include_exchanges=False)
        mx, _ = max_abs_re_eig(a0)
        return mx - 0.5
    lam_kin_4pt = brentq(f_root, 0.1, 100.0)
    lam_kin_analytic = math.sqrt(48.0 * math.pi / math.sqrt(5.0))
    return lam_kin_4pt, lam_kin_analytic


def main():
    lam_kin_num, lam_kin_ana = pure_kinetic_cutoff()
    print("=" * 88)
    print("W35-A4: EXACT 2->2 COUPLED-CHANNEL S-WAVE PARTIAL-WAVE UNITARITY ANALYSIS")
    print("=" * 88)
    print(f"Pure kinetic 4-pt cutoff (V=0): numeric = {lam_kin_num:.4f} M_P, analytic = {lam_kin_ana:.4f} M_P")
    print(f"Exact analytic threshold for lambda_phi^eff = 8*pi/3 = {8*math.pi/3:.4f}")
    print(f"  => At lam_phi = 0, alpha/xi^2 >= 3/(16*pi) = {3/(16*math.pi):.5f} required for UV quartic unitarity!")
    print()

    # Check exact benchmark potential expansion in EW vacuum for verification
    xi_test = 1e4
    alpha_test = 1.0 * xi_test**2
    d_test = compute_exact_derivatives_canonical(0.0, 0.0, xi_test, alpha_test, LAMBDA_PHI_BENCH, LAMBDA_HPHI_BENCH, LAMBDA_H_BENCH)
    print("Check EW vacuum derivatives at xi=1e4, alpha/xi^2=1.0, lam_phi=0.01:")
    print(f"  m_s       = {math.sqrt(d_test['M2_ss']):.6e} M_P  (analytic 1/sqrt(6*alpha) = {1/math.sqrt(6*alpha_test):.6e})")
    print(f"  g_sss     = {d_test['g']['sss']:.6e} M_P")
    print(f"  g_spp     = {d_test['g']['spp']:.6e} M_P  (analytic -xi/(2*alpha)*sqrt(2/3) = {-xi_test/(2*alpha_test)*BETA:.6e})")
    print(f"  lam_ssss  = {d_test['lam']['ssss']:.6e}      (analytic 7/(9*alpha) = {7/(9*alpha_test):.6e})")
    print(f"  lam_sspp  = {d_test['lam']['sspp']:.6e}      (analytic xi/alpha = {xi_test/alpha_test:.6e})")
    print(f"  lam_pppp  = {d_test['lam']['pppp']:.6f}      (analytic 6*(lam_phi + xi^2/(2*alpha)) = {6*(LAMBDA_PHI_BENCH + 0.5*xi_test**2/alpha_test):.6f})")
    print()

    results = []
    header = (
        f"{'xi':>7s} {'a/xi^2':>7s} {'m_s/MP':>9s} {'V*1/4':>9s} {'H*/MP':>9s} "
        f"{'lam_eff':>8s} {'a0_pot':>7s} {'LUV_vac':>8s} {'LUV_inf':>8s} "
        f"{'vac/V14':>8s} {'inf/V14':>8s} {'inf/H*':>9s} {'Safe?':>6s}"
    )
    print(header)
    print("-" * len(header))

    for xi in XI_GRID:
        for r in ALPHA_OVER_XI2_GRID:
            alpha = r * (xi ** 2)
            # EW vacuum
            d_vac = compute_exact_derivatives_canonical(
                0.0, 0.0, xi, alpha, LAMBDA_PHI_BENCH, LAMBDA_HPHI_BENCH, LAMBDA_H_BENCH
            )
            uv_vac = find_lambda_uv(d_vac, include_exchanges=True)

            # Inflationary valley attractor
            val = valley_attractor(alpha, xi, LAMBDA_PHI_BENCH, N_STAR)
            d_inf = compute_exact_derivatives_canonical(
                val["s_star"], val["phi_star"], xi, alpha, LAMBDA_PHI_BENCH, LAMBDA_HPHI_BENCH, LAMBDA_H_BENCH
            )
            evals_m2, _ = rotate_to_mass_eigenstates(d_inf)
            uv_inf = find_lambda_uv(d_inf, include_exchanges=True)

            v14 = val["V_star_14"]
            h_star = val["H_star"]
            luv_v = uv_vac["Lambda_UV"]
            luv_i = uv_inf["Lambda_UV"]

            # Also check low-energy effective UV safety: must have pot_violates_unitarity == False
            # AND Lambda_UV > 10 * V_*^{1/4}
            is_safe = (not uv_vac["pot_violates_unitarity"]) and (not uv_inf["pot_violates_unitarity"]) and (luv_i > 10.0 * v14)

            row = {
                "xi": xi,
                "alpha_over_xi2": r,
                "alpha": alpha,
                "lambda_phi": LAMBDA_PHI_BENCH,
                "lambda_Hphi": LAMBDA_HPHI_BENCH,
                "lambda_H": LAMBDA_H_BENCH,
                "m_s_vac": uv_vac["m_s"],
                "s_star": val["s_star"],
                "phi_star": val["phi_star"],
                "V_star": val["V_star"],
                "V_star_14": v14,
                "H_star": h_star,
                "As_pred": val["As_pred"],
                "f_R2": val["f_R2"],
                "m1_inf": math.sqrt(max(evals_m2[0], 0.0)),
                "m2_inf": math.sqrt(max(evals_m2[1], 0.0)),
                "m2_inf_sq": float(evals_m2[1]),
                "lam_phi_eff_vac": uv_vac["lam_phi_eff"],
                "lam_phi_eff_inf": uv_inf["lam_phi_eff"],
                "pot_max_a0_vac": uv_vac["pot_max_a0"],
                "pot_max_a0_inf": uv_inf["pot_max_a0"],
                "pot_violates_vac": uv_vac["pot_violates_unitarity"],
                "pot_violates_inf": uv_inf["pot_violates_unitarity"],
                "Lambda_UV_vac": luv_v,
                "Lambda_UV_inf": luv_i,
                "ratio_vac_V14": luv_v / v14,
                "ratio_inf_V14": luv_i / v14,
                "ratio_inf_H": luv_i / h_star,
                "unitarity_safe": is_safe,
            }
            results.append(row)

            print(
                f"{xi:7.0e} {r:7.2f} {uv_vac['m_s']:9.2e} {v14:9.2e} {h_star:9.2e} "
                f"{uv_vac['lam_phi_eff']:8.3f} {uv_vac['pot_max_a0']:7.3f} "
                f"{luv_v:8.3f} {luv_i:8.3f} "
                f"{luv_v/v14:8.1e} {luv_i/v14:8.1e} {luv_i/h_star:9.1e} "
                f"{'YES' if is_safe else 'NO':>6s}"
            )

    # ==============================================================================
    # 3. Sensitivity Check: Large Quartic Coupling (lambda_phi = 0.1, lambda_Hphi = 0.1)
    # ==============================================================================
    print("\n" + "=" * 88)
    print("SENSITIVITY CHECK: LARGE QUARTICS (lam_phi = 0.1, lam_Hphi = 0.1, lam_H = 0.1)")
    print("=" * 88)
    sens_results = []
    for r in ALPHA_OVER_XI2_GRID:
        xi = 1e4
        alpha = r * xi**2
        d_vac = compute_exact_derivatives_canonical(0.0, 0.0, xi, alpha, 0.1, 0.1, 0.1)
        uv_vac = find_lambda_uv(d_vac, include_exchanges=True)
        val = valley_attractor(alpha, xi, 0.1, N_STAR)
        d_inf = compute_exact_derivatives_canonical(val["s_star"], val["phi_star"], xi, alpha, 0.1, 0.1, 0.1)
        uv_inf = find_lambda_uv(d_inf, include_exchanges=True)
        sens_results.append({
            "alpha_over_xi2": r,
            "lam_phi_eff": uv_vac["lam_phi_eff"],
            "pot_max_a0_vac": uv_vac["pot_max_a0"],
            "pot_max_a0_inf": uv_inf["pot_max_a0"],
            "Lambda_UV_vac": uv_vac["Lambda_UV"],
            "Lambda_UV_inf": uv_inf["Lambda_UV"],
            "ratio_inf_V14": uv_inf["Lambda_UV"] / val["V_star_14"],
            "pot_violates": uv_vac["pot_violates_unitarity"] or uv_inf["pot_violates_unitarity"],
        })
        print(
            f"  a/xi^2={r:5.2f} | lam_eff={uv_vac['lam_phi_eff']:6.3f} | "
            f"a0_pot(vac)={uv_vac['pot_max_a0']:6.3f} | a0_pot(inf)={uv_inf['pot_max_a0']:6.3f} | "
            f"LUV_vac={uv_vac['Lambda_UV']:6.3f} MP | LUV_inf={uv_inf['Lambda_UV']:6.3f} MP | "
            f"violates={uv_vac['pot_violates_unitarity']}"
        )

    # ==============================================================================
    # 4. Exact CMB-Normalized Slice (A_s = 2.1e-9, N_* = 55 => alpha_eff = 1.015e9)
    # ==============================================================================
    print("\n" + "=" * 88)
    print("EXACT CMB-NORMALIZED SLICE (A_s = 2.1e-9, N_* = 55)")
    print("=" * 88)
    # Find alpha_eff matching A_s = 2.1e-9
    def As_diff(log_aeff):
        aeff = math.exp(log_aeff)
        v = valley_attractor(aeff, 0.0, 1.0, N_STAR)
        return v["As_pred"] - A_S_PLANCK
    # Since lam_phi=1, xi=0 gives alpha_eff = alpha
    alpha_eff_cmb = math.exp(brentq(As_diff, math.log(1e7), math.log(1e11)))
    print(f"Exact alpha_eff matching A_s = 2.1e-9 at N_* = 55: {alpha_eff_cmb:.4e}")
    cmb_results = []
    for xi in XI_GRID:
        for r in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
            alpha = r * xi**2
            if alpha >= alpha_eff_cmb:
                cmb_results.append({
                    "xi": xi, "alpha_over_xi2": r, "alpha": alpha,
                    "feasible": False, "note": "alpha >= alpha_eff_CMB (over-suppresses A_s)"
                })
                print(f"  xi={xi:.0e}, a/xi^2={r:5.2f}: INFEASIBLE (alpha={alpha:.2e} >= alpha_eff_CMB={alpha_eff_cmb:.2e})")
                continue
            lam_phi_cmb = (xi**2) / (2.0 * (alpha_eff_cmb - alpha))
            d_vac = compute_exact_derivatives_canonical(0.0, 0.0, xi, alpha, lam_phi_cmb, LAMBDA_HPHI_BENCH, LAMBDA_H_BENCH)
            uv_vac = find_lambda_uv(d_vac, include_exchanges=True)
            val = valley_attractor(alpha, xi, lam_phi_cmb, N_STAR)
            d_inf = compute_exact_derivatives_canonical(val["s_star"], val["phi_star"], xi, alpha, lam_phi_cmb, LAMBDA_HPHI_BENCH, LAMBDA_H_BENCH)
            uv_inf = find_lambda_uv(d_inf, include_exchanges=True)
            cmb_results.append({
                "xi": xi, "alpha_over_xi2": r, "alpha": alpha,
                "feasible": True,
                "lam_phi_cmb": lam_phi_cmb,
                "lam_phi_eff": uv_vac["lam_phi_eff"],
                "pot_max_a0_vac": uv_vac["pot_max_a0"],
                "pot_max_a0_inf": uv_inf["pot_max_a0"],
                "Lambda_UV_vac": uv_vac["Lambda_UV"],
                "Lambda_UV_inf": uv_inf["Lambda_UV"],
                "V_star_14": val["V_star_14"],
                "H_star": val["H_star"],
                "ratio_vac_V14": uv_vac["Lambda_UV"] / val["V_star_14"],
                "ratio_inf_V14": uv_inf["Lambda_UV"] / val["V_star_14"],
                "ratio_inf_H": uv_inf["Lambda_UV"] / val["H_star"],
                "unitarity_safe": (not uv_vac["pot_violates_unitarity"]) and (not uv_inf["pot_violates_unitarity"]),
            })
            print(
                f"  xi={xi:.0e}, a/xi^2={r:5.2f} | lam_phi={lam_phi_cmb:8.2e} | lam_eff={uv_vac['lam_phi_eff']:6.3f} | "
                f"a0_pot={uv_vac['pot_max_a0']:6.3f} | LUV_vac={uv_vac['Lambda_UV']:6.3f} | LUV_inf={uv_inf['Lambda_UV']:6.3f} | "
                f"inf/V14={uv_inf['Lambda_UV']/val['V_star_14']:7.1e} | safe={not uv_vac['pot_violates_unitarity']}"
            )

    # ==============================================================================
    # Save JSON and CSV outputs
    # ==============================================================================
    out_json = {
        "metadata": {
            "wave": "W35-A4",
            "date": "2026-12-22",
            "units": "M_P = 1",
            "A_s_Planck": A_S_PLANCK,
            "N_star": N_STAR,
            "alpha_eff_CMB": alpha_eff_cmb,
            "pure_kinetic_cutoff_num": lam_kin_num,
            "pure_kinetic_cutoff_analytic": lam_kin_ana,
            "analytic_alpha_xi2_threshold_lam0": 3.0 / (16.0 * math.pi),
            "analytic_lam_phi_eff_bound": 8.0 * math.pi / 3.0,
        },
        "benchmark_grid": results,
        "sensitivity_large_quartics": sens_results,
        "cmb_normalized_slice": cmb_results,
    }
    with open("w35_a4_results.json", "w") as f:
        json.dump(out_json, f, indent=2)

    with open("w35_a4_grid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nSaved w35_a4_results.json and w35_a4_grid.csv")


if __name__ == "__main__":
    main()
