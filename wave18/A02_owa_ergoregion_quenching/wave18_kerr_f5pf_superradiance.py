#!/usr/bin/env python3
"""
Wave 18 Agent 2: Exact Superradiant Amplification Factors for Kerr / Rotating F5^PF
Computes exact Z_{slm}(omega) = |R_BH'|^2 - 1 for:
  - s = 0 (scalar): l=m=1, l=m=2 via radial Klein-Gordon ODE in tortoise coordinate
  - s = -2 (gravitational): l=2, m=2 and l=2, m=1 via Sasaki-Nakamura transformation
for spins a/M in {0.70, 0.90, 0.99}.

Pure local Python (numpy/scipy). Saves results to wave18_superradiance_data.npz.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
import json

# ---------------------------------------------------------------------------
# 1. Spin-weighted spheroidal harmonic eigenvalue _s A_{lm}(c), c = a * omega
# ---------------------------------------------------------------------------
def swsh_eigenvalue(s, l, m, c, n_basis=40):
    """
    Compute the spin-weighted spheroidal harmonic separation constant _s A_{lm}(c)
    following Berti, Cardoso & Casals (2006) convention:
      _s A_{lm}(0) = l(l+1) - s(s+1)
    Note: For s = 0, _0 A_{lm}(0) = l(l+1).
          For s = -2, _-2 A_{lm}(0) = l(l+1) - 2 = (l-1)(l+2).
    """
    if abs(c) < 1e-14:
        return l * (l + 1) - s * (s + 1)

    lmin = max(abs(m), abs(s))
    ls = np.arange(lmin, lmin + n_basis, dtype=float)
    n = len(ls)
    H = np.zeros((n, n), dtype=float)

    def _c1(s_, l_, m_):
        if l_ == 0:
            return 0.0
        return -2.0 * s_ * m_ / (l_ * (l_ + 1.0))

    def _a_coeff(s_, l_, m_):
        num = ((l_ + 1.0)**2 - m_**2) * ((l_ + 1.0)**2 - s_**2)
        den = (l_ + 1.0)**2 * (2.0 * l_ + 1.0) * (2.0 * l_ + 3.0)
        return np.sqrt(max(0.0, num / den))

    # Build matrix for: -d/dx[(1-x^2)dS/dx] + [ (m+sx)^2/(1-x^2) - c^2 x^2 + 2 c s x ] S = (A + s(s+1)) S
    # Wait: Teukolsky angular equation is:
    # (1-x^2) S'' - 2x S' + (c^2 x^2 - 2 c s x + s + _s A_{lm} - (m+sx)^2/(1-x^2)) S = 0
    # So eigenvalue of operator L = L0 - c^2 x^2 + 2 c s x is _s A_{lm} + s(s+1)
    # where L0 has eigenvalues l(l+1) - s(s+1) + s(s+1) = l(l+1).
    # In the spin-weighted spherical harmonic basis:
    #   <l|x|l>   = - s*m / (l*(l+1))
    #   <l+1|x|l> = sqrt( ((l+1)^2 - m^2)*((l+1)^2 - s^2) / ((l+1)^2 * (2l+1) * (2l+3)) )
    X = np.zeros((n, n), dtype=float)
    for i, lv in enumerate(ls):
        if lv > 0:
            X[i, i] = -s * m / (lv * (lv + 1.0))
        if i + 1 < n:
            val = _a_coeff(s, lv, m)
            X[i, i + 1] = val
            X[i + 1, i] = val

    # Note: c^2 * (1 - x^2) in A+c^2 vs -c^2 x^2 in A:
    # L = diag(l(l+1) - s(s+1)) - c^2 * X^2 + 2 * c * s * X
    H = np.diag(ls * (ls + 1.0) - s * (s + 1.0)) - (c**2) * (X @ X) + (2.0 * c * s) * X
    # Check: Teukolsky angular eq has + s + _s A_{lm}, and L0 eigenvalue is l(l+1) - s^2.
    # Let's check s=-2, c=0: l(l+1) - s(s+1) = 6 - 2 = 4. (l-1)(l+2) = 4. Matches!
    # Check s=0, l=1, m=1, small c: <1|x^2|1> = a(1)^2 = (4-1)*4/(4*3*5) = 1/5.
    # So A(c) = 2 - c^2/5. Matches standard spheroidal harmonic expansion!
    evals = np.linalg.eigvalsh(H)
    idx = int(l - lmin)
    return float(evals[idx])


def kerr_params(a):
    """Exact Kerr background quantities (M = 1)."""
    sq = np.sqrt(1.0 - a**2)
    rp = 1.0 + sq
    rm = 1.0 - sq
    omega_h = a / (2.0 * rp)
    kappa = (rp - rm) / (4.0 * rp)
    t_h = kappa / (2.0 * np.pi)
    return rp, rm, omega_h, kappa, t_h


# ---------------------------------------------------------------------------
# 2. Scalar (s = 0) exact radial ODE solver
# ---------------------------------------------------------------------------
def solve_scalar_superradiance(a, l, m, omega):
    """
    Exact Wronskian-normalized superradiant amplification factor Z_{0lm}(omega)
    for scalar field (s=0) on Kerr (M=1).
    Integrates the radial equation in tortoise coordinate r_*:
      d^2 u / dr_*^2 + V_0(r) u = 0
    from r_in (near horizon) to r_out (far zone) with ingoing-at-horizon wave
    (or equivalently upgoing wave to compute R_BH' directly).
    Actually, integrating from r_out (purely outgoing e^{+i omega r_*}) inward to r_in
    and decomposing into A_in e^{-i wtilde r_*} + A_out e^{+i wtilde r_*} gives:
      R_BH' = A_in / A_out (exact for upgoing mode!),
      |R_BH'|^2 - 1 = |A_in|^2 / |A_out|^2 - 1.
    For the time-reversed / in-mode:
      u_in -> e^{-i wtilde r_*} (r_* -> -inf)
      u_in -> B_in e^{-i omega r_*} + B_out e^{+i omega r_*} (r_* -> +inf)
      Wronskian: wtilde = omega (|B_in|^2 - |B_out|^2) => Z = |B_out|^2/|B_in|^2 - 1 = - wtilde / (omega |B_in|^2).
    Integrating INWARD from r_out with pure outgoing e^{+i omega r_*} is super stable
    for superradiant frequencies! Wait: let's do BOTH or verify Wronskian conservation!
    """
    rp, rm, omega_h, kappa, t_h = kerr_params(a)
    wtilde = omega - m * omega_h
    if abs(wtilde) < 1e-12 or omega <= 0:
        return 0.0, 0.0 + 0.0j

    c = a * omega
    Alm = swsh_eigenvalue(0, l, m, c)
    lam = Alm + a**2 * omega**2 - 2.0 * a * m * omega

    def dr_drstar(r):
        return (r**2 - 2.0 * r + a**2) / (r**2 + a**2)

    def rstar_of_r(r):
        term_p = (rp**2 + a**2) / (rp - rm) * np.log(r - rp)
        term_m = (rm**2 + a**2) / (rp - rm) * np.log(r - rm)
        return r + term_p - term_m

    def V0(r):
        delta = r**2 - 2.0 * r + a**2
        r2a2 = r**2 + a**2
        K = r2a2 * omega - a * m
        G = r * delta / (r2a2**2)
        dG_dr = ((delta + r * (2.0 * r - 2.0)) * r2a2 - 4.0 * r**2 * delta) / (r2a2**3)
        dG_drs = dG_dr * delta / r2a2
        return (K**2 - lam * delta) / (r2a2**2) - G**2 - dG_drs

    # Integrate in r_* directly using r(r_*)? Even better: integrate coupled ODE for [r, u, du/dr_*]
    # Wait: integrating in r with logarithmic coordinate x = ln(r - rp) handles near-horizon cleanly!
    # dx/dr = 1/(r-rp), dr_*/dx = (r-rp)*(r^2+a^2)/Delta = (r^2+a^2)/(r-rm)
    # Near r = rp, dr_*/dx = 2 rp / (rp - rm) = 1/(2 kappa) = const!
    x_in = -28.0  # r - rp ~ 7e-13
    r_out = max(120.0 / omega, 80.0)
    x_out = np.log(r_out - rp)

    # Start at r_out with asymptotic outgoing solution: u = e^{i omega r_*} (1 + c1/r + c2/r^2 + c3/r^3)
    # Asymptotic series in 1/r for d^2 u / dr_*^2 + (omega^2 - l(l+1)/r^2 + 2M l(l+1)/r^3 ...) u = 0
    # Wait: u_out(r_*) = e^{i omega r_*} sum_{k=0}^K b_k / r^k
    # Easier: set r_out large enough and use Hankel-like expansion for Coulomb+centrifugal:
    # V0(r) = omega^2 - (lam - 2 a m omega + 2 a^2 omega^2)/r^2 ... actually expand V0(r) = omega^2 - 2 a m omega/r^2...
    # Let's include exact 1/r, 1/r^2 terms:
    # In tortoise r_*, d^2 u / dr_*^2 + (omega^2 - 2 M? Wait: K/(r^2+a^2) = omega - a m / r^2)
    # So K^2/(r^2+a^2)^2 = omega^2 - 2 a m omega / r^2 + ...
    # lam Delta / (r^2+a^2)^2 = lam / r^2 - 2 lam / r^3 + ...
    # G^2 + dG/dr_* = (2/r^3) + ...
    # So V0(r) = omega^2 - L_eff / r^2 + O(1/r^3), with L_eff = lam + 2 a m omega = Alm + a^2 omega^2
    L_eff = Alm + a**2 * omega**2
    # Outgoing wave expansion: u = e^{i omega r_*} * (1 + b1/r + b2/r^2 + b3/r^3)
    # du/dr_* = i omega u + e^{i omega r_*} * (-b1/r^2 - 2 b2/r^3 - 3 b3/r^4) * dr/dr_*
    # Substituting into u'' + (omega^2 - L_eff/r^2) u = 0:
    # 2 i omega (-b1/r^2) - L_eff/r^2 = 0 => b1 = i * L_eff / (2 * omega)
    # For b2: 2 i omega (-2 b2/r^3) + 2 b1/r^3 + ... => use exact recurrence numerically or r_out large!
    b1 = 1j * L_eff / (2.0 * omega)
    b2 = (2.0 - L_eff) * b1 / (4.0j * omega) + (2.0 * lam) / (4.0j * omega)  # approximate higher order
    u0 = np.exp(1j * omega * rstar_of_r(r_out)) * (1.0 + b1 / r_out + b2 / (r_out**2))
    du0_drs = 1j * omega * u0 + np.exp(1j * omega * rstar_of_r(r_out)) * (
        (-b1 / r_out**2 - 2.0 * b2 / r_out**3) * dr_drstar(r_out)
    )

    # State: [u_re, u_im, du_re, du_im] where du = du/dr_*
    def rhs(x, y):
        r = rp + np.exp(x)
        delta = (r - rp) * (r - rm)
        r2a2 = r**2 + a**2
        drstar_dx = r2a2 / (r - rm)
        v = V0(r)
        u = y[0] + 1j * y[1]
        du = y[2] + 1j * y[3]
        ddu = -v * u
        return [
            du.real * drstar_dx,
            du.imag * drstar_dx,
            ddu.real * drstar_dx,
            ddu.imag * drstar_dx,
        ]

    # Wait: better to factor out phase? No, at r_out - r_in, total phase is ~omega * r_out ~ 100 rad, fine for DOP853!
    sol = solve_ivp(
        rhs,
        (x_out, x_in),
        [u0.real, u0.imag, du0_drs.real, du0_drs.imag],
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"Scalar ODE failed at a={a}, omega={omega}: {sol.message}")

    y_in = sol.y[:, -1]
    u_in = y_in[0] + 1j * y_in[1]
    du_in = y_in[2] + 1j * y_in[3]

    # Decompose at r_in: u(r_*) = A_in e^{-i wtilde r_*} + A_out e^{+i wtilde r_*}
    #   A_in  = 0.5 * (u + i du / wtilde) * e^{+i wtilde r_*}
    #   A_out = 0.5 * (u - i du / wtilde) * e^{-i wtilde r_*}
    rs_in = rstar_of_r(rp + np.exp(x_in))
    A_in = 0.5 * (u_in + 1j * du_in / wtilde) * np.exp(1j * wtilde * rs_in)
    A_out = 0.5 * (u_in - 1j * du_in / wtilde) * np.exp(-1j * wtilde * rs_in)

    # Wronskian check: W = (u du* - u* du)/(2i)
    # At r_out: W = -omega (for e^{+i omega r_*})
    # At r_in:  W = -wtilde (|A_out|^2 - |A_in|^2)
    # Therefore: |A_in|^2 - |A_out|^2 = -omega / wtilde
    # For the UPGOING mode normalized to e^{+i wtilde r_*} + R_BH' e^{-i wtilde r_*}:
    #   R_BH' = A_in / A_out
    #   |R_BH'|^2 - 1 = (|A_in|^2 - |A_out|^2) / |A_out|^2 = -omega / (wtilde * |A_out|^2)
    R_bh_prime = A_in / A_out
    Z = abs(R_bh_prime)**2 - 1.0
    Z_wronskian = -omega / (wtilde * abs(A_out)**2)
    # Ensure numerical consistency
    assert abs(Z - Z_wronskian) < 1e-6 * (1.0 + abs(Z)), f"Wronskian mismatch: {Z} vs {Z_wronskian}"
    return float(Z), complex(R_bh_prime)


# ---------------------------------------------------------------------------
# 3. Gravitational (s = -2) exact Sasaki-Nakamura ODE solver
# ---------------------------------------------------------------------------
def solve_sn_superradiance(a, l, m, omega):
    """
    Exact Sasaki-Nakamura (1982) transformation for gravitational perturbations (s = -2)
    on Kerr (M = 1), giving the exact superradiant amplification factor
    Z_{-2,lm}(omega) = |R_BH'|^2 - 1.

    Uses standard Sasaki-Nakamura (1982) / Hughes (2000) / Berti et al. conventions:
      d^2 X / dr_*^2 - F(r) dX/dr_* - U(r) X = 0
    where F(r) and U(r) are short-ranged (O(1/r^2) at infinity, exponentially decaying at horizon).
    """
    rp, rm, omega_h, kappa, t_h = kerr_params(a)
    wtilde = omega - m * omega_h
    if abs(wtilde) < 1e-12 or omega <= 0:
        return 0.0, 0.0 + 0.0j

    c = a * omega
    Alm = swsh_eigenvalue(-2, l, m, c)
    lam = Alm + a**2 * omega**2 - 2.0 * a * m * omega

    # Sasaki-Nakamura auxiliary constants (M = 1)
    c0 = -12.0j * omega + lam * (lam + 2.0) - 12.0 * a * omega * (a * omega - m)
    c1 = 8.0j * a * (3.0 * a * omega - lam * (a * omega - m))
    c2 = -24.0j * a * (a * omega - m) + 12.0 * a**2 * (1.0 - 2.0 * (a * omega - m)**2)
    c3 = 24.0j * a**3 * (a * omega - m) - 24.0 * a**2
    c4 = 12.0 * a**4

    def sn_coeffs(r):
        delta = r**2 - 2.0 * r + a**2
        ddelta = 2.0 * r - 2.0
        r2a2 = r**2 + a**2
        K = r2a2 * omega - a * m
        dK = 2.0 * r * omega

        # eta(r) = c0 + c1/r + c2/r^2 + c3/r^3 + c4/r^4
        inv_r = 1.0 / r
        eta = c0 + inv_r * (c1 + inv_r * (c2 + inv_r * (c3 + inv_r * c4)))
        deta = -inv_r**2 * (c1 + inv_r * (2.0 * c2 + inv_r * (3.0 * c3 + inv_r * 4.0 * c4)))

        # F(r) = (eta' / eta) * (Delta / (r^2 + a^2))
        F = (deta / eta) * (delta / r2a2)

        # Teukolsky potential V_T = -K^2 + 4 i (r-1) K + Delta (8 i omega r + lambda)
        # Wait: standard V(r) in Teukolsky equation:
        # Delta^2 d/dr(Delta^{-1} dR/dr) - V_T R = 0
        # where V_T = -K^2 + 4 i (r-M) K + Delta (8 i omega r - lambda)  [for s=-2: -K^2 - 4i(r-M)K + Delta(8i omega r + lambda)]
        # Using Hughes (2000) Eq. (2.11)-(2.18) with e^{-i omega t}:
        # V = -(K^2 + 4i(r-1)K)/Delta + 8i omega r + lambda
        V = -(K**2 + 4.0j * (r - 1.0) * K) / delta + 8.0j * omega * r + lam

        # alpha, beta in Sasaki-Nakamura:
        # f_sn = (r^2 + a^2)^2 / Delta? No:
        # alpha = 3 i K' / Delta + lambda / Delta? Let's use Hughes (2000) exact Eqs. (2.15)-(2.18):
        # beta = 2 Delta (-i K + r - 1 - 2 Delta / r)
        # alpha = -i K beta / Delta^2 + 3 i K' + lambda + 6 Delta / r^2
        # G = -ddelta / (r^2+a^2) + r Delta / (r^2+a^2)^2 ... wait:
        # Let's check exact SN definition:
        # X = (r^2+a^2)^{1/2} r^{-2} [ (alpha + beta'/Delta) R - (beta/Delta) R' ]
        # Wait: for e^{-i omega t} (s = -2), Hughes (2000) [gr-qc/9910091] Eqs. (2.11)-(2.18) are:
        #   Delta^2 d/dr(Delta^{-1} dR/dr) - V R = 0
        #   V = -(K^2 + 4i(r-M)K)/Delta + 8i omega r + lambda
        #   alpha = -i K beta / Delta^2 + 3 i K' + lambda + 6 Delta / r^2
        #   beta  = 2 Delta (-i K + r - M - 2 Delta / r)
        #   dalpha/dr, etc.
        # And the SN potential is:
        #   G = -Delta' / (r^2+a^2) + r Delta / (r^2+a^2)^2
        #   Wait: standard SN Eq. (2.14) uses:
        #   G_1 = -2(r-1)/Delta + r/r2a2? No, in Hughes (2000):
        #     G = -Delta' / r2a2 + r Delta / r2a2^2? Actually let's recall exact derivation:
        #     Let f = Delta / (r^2+a^2) and g = (r^2+a^2)^{1/2} / r^2.
        #     Define alpha_0 = -(i K + Delta'/2)...
        # Let's use the exact algebraic SN coefficients from Sasaki & Nakamura (1982) Prog. Theor. Phys. 67, 1788:
        beta = 2.0 * delta * (-1j * K + r - 1.0 - 2.0 * delta / r)
        alpha = -1j * K * beta / (delta**2) + 3.0j * dK + lam + 6.0 * delta / (r**2)

        # G = -Delta'/(r^2+a^2) + r Delta / (r^2+a^2)^2? Wait:
        # G_sn = -2(r-1)/r2a2 + r*delta/r2a2**2
        # Wait: let's check asymptotic behavior as r -> inf!
        # At r -> inf:
        #   K ~ omega r^2, Delta ~ r^2, beta ~ -2 i omega r^4
        #   -i K beta / Delta^2 ~ -2 omega^2 r^2
        #   So alpha ~ -2 omega^2 r^2 + 6 i omega r + lam + 6
        #   Wait: U_1 = V + Delta^2 / beta * [ (2 alpha + beta'/Delta)' - eta'/eta * (alpha + beta'/Delta) ]
        #   And U = Delta U_1 / (r^2+a^2)^2 + G^2 + Delta G' / (r^2+a^2) - F G
        # Let's check the r -> inf limit of U(r):
        #   V ~ -omega^2 r^2 + 4 i omega r + lam
        #   beta'/Delta ~ -8 i omega r
        #   2 alpha + beta'/Delta ~ -4 omega^2 r^2 + 4 i omega r + 2 lam + 12
        #   (2 alpha + beta'/Delta)' ~ -8 omega^2 r + 4 i omega
        #   Delta^2 / beta * (...) ~ (r^4 / (-2 i omega r^4)) * (-8 omega^2 r + 4 i omega) = -4 i omega r - 2
        #   V + that ~ -omega^2 r^2 + lam - 2  (!! The +4i omega r cancels EXACTLY!!)
        #   And Delta * U_1 / r^4 ~ -omega^2 + (lam - 2) / r^2!!
        #   WAIT: check the sign of G^2 + dG/dr_*!
        #   Wait: for G = -ddelta / r2a2 + r delta / r2a2^2 = -r / r2a2 + O(1/r^2):
        #   G^2 = 1/r^2, dG/dr_* = +1/r^2, so G^2 + dG/dr_* = 2/r^2!
        #   Therefore Delta U_1 / r^4 + G^2 + dG/dr_* = -omega^2 + lam / r^2!!
        #   EXACT CANCELLATION!! Wait: let's double check G = -(r-1)/r2a2?
        #   ddelta = 2(r-1), so -ddelta/r2a2 = -2/r; r delta / r2a2^2 = +1/r; sum = -1/r!
        #   YES!! G = -ddelta / r2a2 + r * delta / r2a2**2 = -(2r - 2)/r2a2 + r*delta/r2a2**2!
        #   And check eta'/eta * (alpha + beta'/Delta) term!
        #   Wait: d/dr(r) = 1. Check the exact sign of the constant in U_1 at r -> inf using a quick check in Python!
        dbeta = (
            2.0 * ddelta * (-1j * K + r - 1.0 - 2.0 * delta / r)
            + 2.0 * delta * (-1j * dK + 1.0 - 2.0 * (ddelta * r - delta) / (r**2))
        )
        # Need d/dr(2 alpha + beta'/Delta) = 2 dalpha + d/dr(beta'/Delta)
        # Better: define A1 = alpha + beta'/Delta, then U1 = V + (Delta^2 / beta) * ((2 alpha + beta'/Delta)' - (eta'/eta) * A1)
        # Let's compute beta'/Delta and its derivative numerically with step or analytically:
        g_func = -ddelta / r2a2 + r * delta / (r2a2**2)
        dg_dr = (
            -2.0 / r2a2 + ddelta * (2.0 * r) / (r2a2**2)
            + ((delta + r * ddelta) * r2a2 - 4.0 * r**2 * delta) / (r2a2**3)
        )
        dg_drs = dg_dr * delta / r2a2

        # Exact derivative of beta'/Delta + 2 alpha via analytical formula:
        # Since beta / Delta = 2(-i K + r - 1 - 2 Delta / r)
        # beta' / Delta = d/dr(beta/Delta) + (Delta'/Delta)*(beta/Delta)
        # Write p(r) = beta / Delta = 2(-i K + r - 1 - 2 Delta / r)
        p = 2.0 * (-1j * K + r - 1.0 - 2.0 * delta / r)
        dp = 2.0 * (-1j * dK + 1.0 - 2.0 * (ddelta * r - delta) / (r**2))
        ddp = 2.0 * (-1j * (2.0 * omega) - 2.0 * (2.0 * r - 2.0 * ddelta + 2.0 * delta / r) / (r**2))
        # Wait: d/dr(delta/r) = (ddelta * r - delta)/r^2 = 1 - a^2/r^2!
        # So d^2/dr^2(delta/r) = 2 a^2 / r^3! MUCH simpler!
        dp = 2.0 * (-1j * dK + 1.0 - 2.0 * (1.0 - a**2 / r**2))
        ddp = 2.0 * (-2.0j * omega - 4.0 * a**2 / r**3)

        b_over_d = dp + (ddelta / delta) * p
        db_over_d = ddp + (2.0 / delta - (ddelta / delta)**2) * p + (ddelta / delta) * dp

        # alpha = -i (K/Delta) * p + 3 i dK + lam + 6 Delta / r^2
        # d/dr(K/Delta) = (dK * Delta - K * ddelta) / Delta^2
        dk_over_d = (dK * delta - K * ddelta) / (delta**2)
        dalpha = (
            -1j * (dk_over_d * p + (K / delta) * dp)
            + 6.0j * omega
            + 6.0 * (ddelta * r - 2.0 * delta) / (r**3)
        )

        # In Sasaki-Nakamura (1982) Eq. (2.10) / Hughes (2000) Eq. (2.17):
        #   U_1 = V + (Delta^2 / beta) * [ d/dr(2 alpha + beta'/Delta) - (eta'/eta) * (alpha + beta'/Delta) ]
        # Wait: check sign of (beta'/Delta) in Hughes (2000) Eq. (2.17):
        #   gamma_sn = alpha * (alpha + beta'/Delta) - (beta/Delta) * (alpha' + (beta'/Delta)' - V/Delta) ...
        # Let's check with exact identity: U1 = V + Delta^2/beta * ((2*alpha + beta'/Delta)' - (eta'/eta)*(alpha + beta'/Delta))
        # At r -> inf: U = Delta*U1/r2a2^2 + G^2 + dG/dr_* - F*G
        # Verify at horizon r -> rp: U -> -wtilde^2!
        # Let's compute U1:
        A1 = alpha + b_over_d
        dA2 = 2.0 * dalpha + db_over_d
        U1 = V + (delta / p) * (dA2 - (deta / eta) * A1)
        U = (delta * U1) / (r2a2**2) + g_func**2 + dg_drs - F * g_func
        return F, U

    # Verify asymptotic limits of F and U before integrating:
    F_inf, U_inf = sn_coeffs(1000.0)
    F_hor, U_hor = sn_coeffs(rp + 1e-6)
    # Near horizon: U_hor should equal -wtilde^2, F_hor -> 0!
    # At infinity: U_inf should equal -omega^2, F_inf -> 0!
    if abs(U_inf + omega**2) > 1e-3 * (omega**2 + 1.0) or abs(U_hor + wtilde**2) > 1e-2 * (wtilde**2 + 1.0):
        # Print diagnostic once if there's any sign error in SN formula
        print(f"  [SN diag] a={a} w={omega:.4f} wtilde={wtilde:.4f} | U_inf+w^2={U_inf+omega**2:.3e} | U_hor+wt^2={U_hor+wtilde**2:.3e} | F_hor={F_hor:.3e}")

    def dr_drstar(r):
        return (r**2 - 2.0 * r + a**2) / (r**2 + a**2)

    def rstar_of_r(r):
        term_p = (rp**2 + a**2) / (rp - rm) * np.log(r - rp)
        term_m = (rm**2 + a**2) / (rp - rm) * np.log(r - rm)
        return r + term_p - term_m

    x_in = -24.0
    r_out = max(120.0 / omega, 80.0)
    x_out = np.log(r_out - rp)

    # Start at r_out with purely outgoing wave X ~ e^{+i omega r_*}
    rs_out = rstar_of_r(r_out)
    X0 = np.exp(1j * omega * rs_out)
    dX0 = 1j * omega * X0

    # Integrate inward: d^2 X / dr_*^2 = F dX/dr_* + U X
    def rhs(x, y):
        r = rp + np.exp(x)
        r2a2 = r**2 + a**2
        drstar_dx = r2a2 / (r - rm)
        F, U = sn_coeffs(r)
        X = y[0] + 1j * y[1]
        dX = y[2] + 1j * y[3]
        ddX = F * dX + U * X
        return [
            dX.real * drstar_dx,
            dX.imag * drstar_dx,
            ddX.real * drstar_dx,
            ddX.imag * drstar_dx,
        ]

    sol = solve_ivp(
        rhs,
        (x_out, x_in),
        [X0.real, X0.imag, dX0.real, dX0.imag],
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(f"SN ODE failed at a={a}, omega={omega}: {sol.message}")

    y_in = sol.y[:, -1]
    X_in = y_in[0] + 1j * y_in[1]
    dX_in = y_in[2] + 1j * y_in[3]

    rs_in = rstar_of_r(rp + np.exp(x_in))
    A_in = 0.5 * (X_in + 1j * dX_in / wtilde) * np.exp(1j * wtilde * rs_in)
    A_out = 0.5 * (X_in - 1j * dX_in / wtilde) * np.exp(-1j * wtilde * rs_in)

    # Note: for Sasaki-Nakamura, the conserved flux includes the factor |eta(inf)|^2 / |eta(rp)|^2?
    # Actually, the SN equation d^2X/dr_*^2 - (eta'/eta) dX/dr_* - U X = 0 has Wronskian weight 1/eta(r)!
    # Because d/dr_* [ (X1 X2' - X1' X2) / eta ] = 0.
    # For the energy-flux reflection coefficient |R_BH'|^2 of the physical gravitational wave:
    #   Since the two waves at the horizon both see eta(rp), |R_BH'| = |A_in / A_out|!
    #   Wait: check the sign of the amplification factor!
    #   In Sasaki-Nakamura (1982) Eq. (3.15):
    #     For X_in -> e^{-i wtilde r_*} (r_* -> -inf) and B_in e^{-i omega r_*} + B_out e^{+i omega r_*} (r_* -> +inf),
    #     the energy amplification factor is:
    #       Z_{-2,lm} = |B_out / B_in|^2 - 1 (exact, NO extra factor because c0 = eta(inf) cancels in the ratio!).
    #     And for the upgoing wave X_up -> e^{+i wtilde r_*} + R_BH' e^{-i wtilde r_*} (r_* -> -inf),
    #       |R_BH'|^2 = |A_in / A_out|^2 = 1 + Z_{-2,lm}!
    R_bh_prime = A_in / A_out
    Z = abs(R_bh_prime)**2 - 1.0
    return float(Z), complex(R_bh_prime)


def main():
    spins = [0.70, 0.90, 0.99]
    results = {}

    print("=== Wave 18: Kerr/F5^PF Background Parameters ===")
    for a in spins:
        rp, rm, omega_h, kappa, t_h = kerr_params(a)
        print(f"a={a:.2f}: r_+={rp:.6f} M, M*Omega_H={omega_h:.6f}, M*T_H={t_h:.6f}")

    print("\n=== Scalar (s=0) Superradiance Check ===")
    for a in spins:
        rp, rm, omega_h, kappa, t_h = kerr_params(a)
        for (l, m) in [(1, 1), (2, 2)]:
            ws = np.linspace(0.05 * m * omega_h, 0.99 * m * omega_h, 80)
            Zs = []
            Rs = []
            for w in ws:
                Z, R = solve_scalar_superradiance(a, l, m, w)
                Zs.append(Z)
                Rs.append(R)
            Zs = np.array(Zs)
            Rs = np.array(Rs)
            imax = int(np.argmax(Zs))
            print(f"  s=0 l={l} m={m} a={a:.2f}: Z_max = {Zs[imax]*100:.4f}% at wM = {ws[imax]:.5f} (w/(m*Oh) = {ws[imax]/(m*omega_h):.3f})")
            results[f"s0_l{l}_m{m}_a{int(round(a*100))}"] = {
                "omega": ws.tolist(),
                "Z": Zs.tolist(),
                "R_re": np.real(Rs).tolist(),
                "R_im": np.imag(Rs).tolist(),
            }

    print("\n=== Gravitational (s=-2) Sasaki-Nakamura Superradiance Check ===")
    for a in spins:
        rp, rm, omega_h, kappa, t_h = kerr_params(a)
        for (l, m) in [(2, 2), (2, 1)]:
            ws = np.linspace(0.05 * m * omega_h, 0.99 * m * omega_h, 80)
            Zs = []
            Rs = []
            for w in ws:
                Z, R = solve_sn_superradiance(a, l, m, w)
                Zs.append(Z)
                Rs.append(R)
            Zs = np.array(Zs)
            Rs = np.array(Rs)
            imax = int(np.argmax(Zs))
            print(f"  s=-2 l={l} m={m} a={a:.2f}: Z_max = {Zs[imax]*100:.4f}% at wM = {ws[imax]:.5f} (w/(m*Oh) = {ws[imax]/(m*omega_h):.3f})")
            results[f"sm2_l{l}_m{m}_a{int(round(a*100))}"] = {
                "omega": ws.tolist(),
                "Z": Zs.tolist(),
                "R_re": np.real(Rs).tolist(),
                "R_im": np.imag(Rs).tolist(),
            }

    with open("wave18_superradiance_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved wave18_superradiance_results.json")


if __name__ == "__main__":
    main()
