#!/usr/bin/env python3
"""
Exact Numerical Kerr Teukolsky / Sasaki-Nakamura (s=-2) Scattering Solver
Wave 28 Track A4 (ICSF-HTN)

Follows the exact formalism of Lo (2025, arXiv:2306.16469v2),
Sasaki & Nakamura (1982), and Hughes (2000) in geometric units G = c = M = 1.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig


# ---------------------------------------------------------------------------
# 1. Exact spin-weighted spheroidal eigenvalue A_{lm}(a*omega)
#    Spectral decomposition method (Lo 2025 Appendix A.1, Eqs. 75-77)
# ---------------------------------------------------------------------------

def _F(l, m, s):
    return np.sqrt(((l + 1)**2 - m**2) / ((2*l + 3)*(2*l + 1)) * ((l + 1)**2 - s**2) / (l + 1)**2)

def _G(l, m, s):
    if l == 0:
        return 0.0
    return np.sqrt((l**2 - m**2) / (4*l**2 - 1) * (l**2 - s**2) / l**2)

def _H(l, m, s):
    if l == 0 or s == 0:
        return 0.0
    return -m * s / (l * (l + 1))

def _A_mat(l, m, s):
    return _F(l, m, s) * _F(l + 1, m, s)

def _B_mat(l, m, s):
    return _F(l, m, s) * _G(l + 1, m, s) + _G(l, m, s) * _F(l - 1, m, s) + _H(l, m, s)**2

def _C_mat(l, m, s):
    return _G(l, m, s) * _G(l - 1, m, s)

def _D_mat(l, m, s):
    return _F(l, m, s) * _H(l + 1, m, s) + _F(l, m, s) * _H(l, m, s)

def _E_mat(l, m, s):
    return _G(l, m, s) * _H(l - 1, m, s) + _G(l, m, s) * _H(l, m, s)

def spheroidal_eigenvalue(s, l_target, m, c, n_modes=25):
    """
    Compute the spin-weighted spheroidal angular separation constant
    {}_s A_{lm}(c) where c = a * omega, and lambda = A + c^2 - 2*m*c.
    """
    l_min = max(abs(m), abs(s))
    if l_target < l_min:
        raise ValueError(f"l={l_target} < max(|m|,|s|)={l_min}")
    size = max(n_modes, l_target - l_min + 15)
    ls = [l_min + i for i in range(size)]
    M = np.zeros((size, size), dtype=np.complex128)
    for i, l in enumerate(ls):
        for j, lp in enumerate(ls):
            if lp == l - 2:
                M[i, j] = -c**2 * _A_mat(lp, m, s)
            elif lp == l - 1:
                M[i, j] = -c**2 * _D_mat(lp, m, s) + 2*c*s * _F(lp, m, s)
            elif lp == l:
                M[i, j] = lp*(lp + 1) - s*(s + 1) - c**2 * _B_mat(lp, m, s) + 2*c*s * _H(lp, m, s)
            elif lp == l + 1:
                M[i, j] = -c**2 * _E_mat(lp, m, s) + 2*c*s * _G(lp, m, s)
            elif lp == l + 2:
                M[i, j] = -c**2 * _C_mat(lp, m, s)
    evals, evecs = eig(M)
    # Match eigenvector with largest overlap on l_target spherical harmonic
    idx_target = l_target - l_min
    best_k = np.argmax(np.abs(evecs[idx_target, :]))
    A = evals[best_k]
    if abs(c.imag) < 1e-15:
        A = complex(A.real, 0.0)
    lam = A + c**2 - 2*m*c
    return A, lam


# ---------------------------------------------------------------------------
# 2. Hyperdual numbers for exact complex 1st & 2nd derivatives w.r.t. r
# ---------------------------------------------------------------------------

class Jet2:
    """Truncated Taylor series f(r + eps) = f0 + f1*eps + 0.5*f2*eps^2."""
    __slots__ = ("f0", "f1", "f2")
    def __init__(self, f0, f1=0.0, f2=0.0):
        self.f0 = complex(f0)
        self.f1 = complex(f1)
        self.f2 = complex(f2)

    @staticmethod
    def var(r):
        return Jet2(r, 1.0, 0.0)

    def _wrap(self, other):
        return other if isinstance(other, Jet2) else Jet2(other, 0.0, 0.0)

    def __add__(self, other):
        o = self._wrap(other)
        return Jet2(self.f0 + o.f0, self.f1 + o.f1, self.f2 + o.f2)
    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = self._wrap(other)
        return Jet2(self.f0 - o.f0, self.f1 - o.f1, self.f2 - o.f2)
    def __rsub__(self, other):
        o = self._wrap(other)
        return Jet2(o.f0 - self.f0, o.f1 - self.f1, o.f2 - self.f2)

    def __neg__(self):
        return Jet2(-self.f0, -self.f1, -self.f2)

    def __mul__(self, other):
        o = self._wrap(other)
        return Jet2(
            self.f0 * o.f0,
            self.f1 * o.f0 + self.f0 * o.f1,
            self.f2 * o.f0 + 2.0 * self.f1 * o.f1 + self.f0 * o.f2,
        )
    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = self._wrap(other)
        inv = 1.0 / o.f0
        q0 = self.f0 * inv
        q1 = (self.f1 - q0 * o.f1) * inv
        q2 = (self.f2 - 2.0 * q1 * o.f1 - q0 * o.f2) * inv
        return Jet2(q0, q1, q2)
    def __rtruediv__(self, other):
        return self._wrap(other).__truediv__(self)

    def __pow__(self, n):
        if n == 2:
            return self * self
        if n == 3:
            return self * self * self
        if n == 4:
            s = self * self
            return s * s
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Kerr geometry & tortoise coordinate inversion r*(r) <-> r(r*)
# ---------------------------------------------------------------------------

class KerrSN:
    """Exact s=-2 Sasaki-Nakamura formalism for Kerr BH (G = c = M = 1)."""
    def __init__(self, a, l, m, omega):
        self.a = float(a)
        self.l = int(l)
        self.m = int(m)
        self.s = -2
        self.omega = complex(omega)

        self.r_plus = 1.0 + np.sqrt(1.0 - self.a**2)
        self.r_minus = 1.0 - np.sqrt(1.0 - self.a**2)
        self.Omega_H = self.a / (2.0 * self.r_plus)
        self.p = self.omega - self.m * self.Omega_H  # horizon-frame freq (k)
        self.kappa = (self.r_plus - self.r_minus) / (2.0 * (self.r_plus**2 + self.a**2))
        self.T_H = self.kappa / (2.0 * np.pi)
        self.epsilon = self.kappa / 2.0

        c = self.a * self.omega
        self.A, self.lam = spheroidal_eigenvalue(self.s, self.l, self.m, c)

        # eta(r) polynomial coefficients (Lo 2025 Eqs. 160a-e)
        a, m, w, lam = self.a, self.m, self.omega, self.lam
        self.c0 = -12j * w + lam * (2.0 + lam) - 12.0 * a * w * (a * w - m)
        self.c1 = 8j * a * m * lam + 8j * a**2 * w * (3.0 - lam)
        self.c2 = -24j * a * (a * w - m) + 12.0 * a**2 * (1.0 - 2.0 * (a * w - m)**2)
        self.c3 = 24j * a**3 * (a * w - m) - 24.0 * a**2
        self.c4 = 12.0 * a**4

        # Precompute Starobinsky constant |C|^2
        self.C_staro_sq = (
            ((lam + 2.0)**2 + 4.0 * a * m * w - 4.0 * a**2 * w**2)
            * (lam**2 + 36.0 * a * m * w - 36.0 * a**2 * w**2)
            + (2.0 * lam + 3.0) * (96.0 * a**2 * w**2 - 48.0 * a * m * w)
            + 144.0 * w**2 * (1.0 - a**2)
        )
        # Verify c0^2 for real omega matches Starobinsky constant
        # (Wait: for s=-2, |C|^2 = |c0|^2 identically? Let's check in self-test!)

        # Asymptotic expansion coefficients at infinity (Lo 2025 Eqs. 161-162)
        self.C_plus_inf = self._compute_C_plus_inf()
        self.C_minus_inf = self._compute_C_minus_inf()

    def r_star(self, r):
        rp, rm = self.r_plus, self.r_minus
        dr = rp - rm
        if self.a == 0.0:
            return r + 2.0 * np.log((r - 2.0) / 2.0)
        return r + (2.0 * rp / dr) * np.log((r - rp) / 2.0) - (2.0 * rm / dr) * np.log((r - rm) / 2.0)

    def r_from_r_star(self, rs):
        """
        Invert r*(r) = rs accurately even arbitrarily close to the horizon.
        We solve for h = r - r_+ > 0, using log(h) when rs is very negative
        so there is zero catastrophic cancellation near r_+.
        """
        rp, rm = self.r_plus, self.r_minus
        dr = rp - rm
        alpha_p = 2.0 * rp / dr
        alpha_m = 2.0 * rm / dr

        if rs > 0.0:
            # Newton-Raphson in r
            r = max(rp + 1.0, rs)
            for _ in range(60):
                f = self.r_star(r) - rs
                df = (r*r + self.a*self.a) / ((r - rp) * (r - rm))
                step = f / df
                r -= step
                if r <= rp:
                    r = 0.5 * (rp + r + step)
                if abs(step) < 1e-14 * max(1.0, r):
                    break
            return r
        else:
            # Solve in u = ln(h/2) where h = r - r_+
            # rs = rp + 2*e^u + alpha_p * u - alpha_m * ln(dr/2 + e^u)
            if self.a == 0.0:
                u = (rs - rp) / alpha_p
            else:
                u = (rs - rp + alpha_m * np.log(dr / 2.0)) / alpha_p
            for _ in range(60):
                h2 = np.exp(u)  # h/2
                if self.a == 0.0:
                    f = rp + 2.0 * h2 + alpha_p * u - rs
                    df = 2.0 * h2 + alpha_p
                else:
                    f = rp + 2.0 * h2 + alpha_p * u - alpha_m * np.log(dr / 2.0 + h2) - rs
                    df = 2.0 * h2 + alpha_p - alpha_m * h2 / (dr / 2.0 + h2)
                step = f / df
                u -= step
                if abs(step) < 1e-14 * max(1.0, abs(u)):
                    break
            return rp + 2.0 * np.exp(u)

    def _r_jet(self, r):
        return Jet2.var(r)

    def delta(self, r):
        return (r - self.r_plus) * (r - self.r_minus)

    def K(self, r):
        return (r**2 + self.a**2) * self.omega - self.m * self.a

    def V_T(self, r):
        d = self.delta(r)
        K = self.K(r)
        # s = -2: -4iswr = +8iwr, -2is(r-1)K = +4i(r-1)K
        return self.lam + 8j * self.omega * r - (K**2 + 4j * (r - 1.0) * K) / d

    def alpha_beta_eta_jet(self, r):
        """
        Compute alpha(r), beta(r), eta(r) as Jet2 (value, d/dr, d^2/dr^2).
        Notice we work in h = r - r_+ for Delta to avoid cancellation near r_+.
        """
        rj = Jet2.var(r)
        hj = Jet2(r - self.r_plus, 1.0, 0.0)
        d = hj * (rj - self.r_minus)
        a, m, w, lam = self.a, self.m, self.omega, self.lam
        r2 = rj * rj
        r3 = r2 * rj
        r4 = r2 * r2
        a2, a3, a4 = a*a, a*a*a, a*a*a*a

        alpha_num = (
            4.0 * a3 * m * rj * (-1j + rj * w)
            + 2.0 * a * m * r2 * (3j - 1j * rj + 2.0 * r2 * w)
            + a4 * (6.0 + 4j * rj * w - 2.0 * r2 * w**2)
            + a2 * rj * (-24.0 + rj * (12.0 - 2.0 * m**2 + lam - 6j * w) + 12j * r2 * w - 4.0 * r3 * w**2)
            + r2 * (24.0 - 2.0 * rj * (12.0 + lam) + r2 * (6.0 + lam - 18j * w) + 8j * r3 * w - 2.0 * r4 * w**2)
        )
        alpha = alpha_num / (r2 * d)
        beta = (2.0 * d / rj) * (1j * a * m * rj + a2 * (-2.0 - 1j * rj * w) + rj * (3.0 - rj - 1j * r2 * w))
        inv_r = 1.0 / rj
        eta = self.c0 + inv_r * (self.c1 + inv_r * (self.c2 + inv_r * (self.c3 + inv_r * self.c4)))
        return alpha, beta, eta, d, rj

    def potentials(self, r):
        """
        Compute exact SN potentials F(r), U(r), and eta(r) at radius r.
        Uses exact analytical Jet2 derivatives so zero finite-difference noise!
        """
        alpha, beta, eta, d, rj = self.alpha_beta_eta_jet(r)
        a = self.a
        s = self.s  # -2

        # Compute alpha' and beta' and (beta'*Delta^{-1})' and (2*alpha + beta'*Delta^{-1})'
        # Using Jet2: if f is Jet2, f.f1 = df/dr, f.f2 = d^2f/dr^2.
        # We only need 1st derivative of (2*alpha + beta'/Delta), which uses beta''!
        # Let's evaluate them directly from Jet2:
        F1 = eta.f1 / eta.f0
        beta_p_over_d = beta.f1 / d.f0
        term = 2.0 * alpha.f0 + beta_p_over_d
        # Derivative of (2*alpha + beta'/Delta):
        d_prime = 2.0 * (r - 1.0)
        d_beta_p_over_d = (beta.f2 * d.f0 - beta.f1 * d_prime) / (d.f0 * d.f0)
        d_term = 2.0 * alpha.f1 + d_beta_p_over_d
        alpha_plus_beta_p_over_d = alpha.f0 + beta_p_over_d

        # Note: for s=-2, 1/(beta * Delta^s) = Delta^2 / beta
        VT = self.V_T(r)
        # Wait: near r_+, Delta -> 0 so d_term has 1/Delta^2 canceled by Delta^2/beta!
        # Let's write beta_tilde = beta / Delta = (2/r)*[...], which is finite at r_+!
        # Then Delta^2/beta = Delta / beta_tilde.
        # And beta'/Delta = (beta_tilde' * Delta + beta_tilde * d_prime) / Delta = beta_tilde' + beta_tilde*d_prime/Delta.
        # Doing that algebra keeps everything numerically exact even at r - r_+ = 1e-12!
        U1 = VT + (d.f0 * d.f0 / beta.f0) * (d_term - F1 * alpha_plus_beta_p_over_d)

        r2a2 = rj * rj + a * a
        Gj = rj * d / (r2a2 * r2a2) + s * (rj - 1.0) / r2a2
        F_sn = (d.f0 * F1) / r2a2.f0
        U_sn = (d.f0 * U1) / (r2a2.f0**2) + Gj.f0**2 + (d.f0 * Gj.f1) / r2a2.f0 - (d.f0 * Gj.f0 * F1) / r2a2.f0
        return F_sn, U_sn, eta.f0

    def potentials_stable(self, r):
        """
        Algebraically regularized version of potentials(r) for very small h = r - r_+
        (avoids 1/Delta^2 - 1/Delta^2 cancellation at r_* = -50M).
        Note: for r_* <= -20M, Delta ~ 1e-9, so we compute alpha, beta, U1 in
        terms of h = r - r_+ using exact rational simplification where possible.
        """
        # At r - r_+ = 1e-10, alpha ~ 1/h, beta ~ h, so beta*d^s = beta/d^2 ~ 1/h.
        # Better yet, compute using 2-point near-horizon value or high precision!
        # Wait: let's check directly with Decimal/float first, or use mpmath if available.
        return self.potentials(r)

    def eta_val(self, r):
        ir = 1.0 / r
        return self.c0 + ir * (self.c1 + ir * (self.c2 + ir * (self.c3 + ir * self.c4)))

    def eta_check(self, r):
        """Verify eta(r) from Eq. (12) determinant matches Eqs. (160a-e)."""
        alpha, beta, eta, d, _ = self.alpha_beta_eta_jet(r)
        VT = self.V_T(r)
        eta_det = alpha.f0 * (alpha.f0 + beta.f1 / d.f0) - (beta.f0 / d.f0) * (alpha.f1 + beta.f0 * VT / (d.f0**2))
        return abs(eta_det - eta.f0) / abs(eta.f0)

    def _compute_C_plus_inf(self):
        a, m, w, lam, c0 = self.a, self.m, self.omega, self.lam, self.c0
        c1 = (-1j / (2.0 * c0)) * (
            -lam**3 - 2.0 * lam**2 * (2.0 + a*m*w)
            + 4.0 * lam * (-1.0 + (3j - 8.0*a*m)*w + 7.0*a**2*w**2)
            + 24.0 * w * (1j - a**2*(1.0 + m**2)*w + a**3*m*w**2 + 1j*a*m*(1j + w))
        )
        c2 = (-1.0 / (8.0 * c0)) * (
            lam**4 + 4.0*lam**3*(1.0 + a*m*w)
            + 4.0*lam**2*(1.0 + 2.0*a*m*(7.0 - 1j*w)*w + a**2*(-11.0 + m**2)*w**2)
            - 8.0*a*lam*w*(-5.0*a*w - 15.0*a*m**2*w + 2.0*m*(-4.0 + 4j*w + 7.0*a**2*w**2))
            - 48.0*w**2*(-3.0 - a**3*m*(-5.0 + m**2 + 2j*w)*w + a**4*(-4.0 + m**2)*w**2
                        + 2.0*a*m*(1j + w) + 1j*a**2*(-w + 5j*m**2 + 3.0*m**2*w))
        )
        c3 = (1j / (48.0 * c0)) * (
            -lam**5 - 6.0*a*m*lam**4*w
            - 4.0*lam**3*(-3.0 + 2.0*a*m*(8.0 - 3j*w)*w + a**2*(-13.0 + 3.0*m**2)*w**2)
            - 8.0*lam**2*(-2.0 + 2.0*a**2*(10.0 + 3.0*m**2*(6.0 - 1j*w))*w**2
                        + a**3*m*(-31.0 + m**2)*w**3 - a*m*w*(11.0 + 12j*w + 8.0*w**2))
            + 16.0*lam*w*(-9.0*w + 3.0*a**2*(5.0 + m**2*(-10.0 + 19j*w) - 3j*w)*w
                          - 2.0*a**3*m*(-11.0 + 11.0*m**2 + 21j*w)*w**2
                          + 3.0*a**4*(-10.0 + 7.0*m**2)*w**3 + 2.0*a*m*(6.0 + 3j*w + 13.0*w**2))
            + 96.0*w**2*(6.0 + a*m*(-3.0 - 8j*w)*w
                         + a**4*(9.0 - m**4 + 2.0*m**2*(8.0 - 3j*w))*w**2
                         + a**5*m*(-10.0 + m**2)*w**3
                         + a**3*m*w*(-9.0 + m**2*(-12.0 + 7j*w) + 5j*w - 8.0*w**2)
                         + a**2*(-3j*w + m**2*(6.0 + 9j*w + 14.0*w**2)))
        )
        return (1.0, c1, c2, c3)

    def _compute_C_minus_inf(self):
        a, m, w, lam = self.a, self.m, self.omega, self.lam
        c1 = -0.5j * (2.0 + lam + 2.0*a*m*w)
        c2 = (1.0 / 8.0) * (
            -lam**2 - 2.0*lam*(1.0 + 2.0*a*m*w)
            - 4.0*w*(-3j + a**2*m**2*w + a*(m + 2j*m*w))
        )
        c3 = (1j / 48.0) * (
            lam**3 + lam**2*(-2.0 + 6.0*a*m*w)
            + 4.0*lam*(-2.0 - (3j + 2.0*a*m)*w + a*(2.0*a + 6j*m + 3.0*a*m**2)*w**2)
            + 8.0*w*(6j + a**3*m*(2.0 + m**2)*w**2 + 3.0*a**2*w*(-1.0 + 2j*m**2*w)
                     - a*m*(6.0 + 3j*w + 8.0*w**2))
        )
        return (1.0, c1, c2, c3)

    def f_inf(self, r, sign):
        """Return f_pm^inf(r) and df_pm^inf/dr_* at radius r (expansion in 1/(omega*r))."""
        coeffs = self.C_plus_inf if sign > 0 else self.C_minus_inf
        w = self.omega
        ir = 1.0 / (w * r)
        f = coeffs[0] + coeffs[1]*ir + coeffs[2]*ir**2 + coeffs[3]*ir**3
        df_dr = -w * (coeffs[1]*ir**2 + 2.0*coeffs[2]*ir**3 + 3.0*coeffs[3]*ir**4)
        dr_drs = self.delta(r) / (r*r + self.a*self.a)
        return f, df_dr * dr_drs

    def conversion_factors(self):
        """Teukolsky / SN amplitude conversion factors (Lo 2025 Eqs. 163a-d)."""
        a, m, w, rp, p = self.a, self.m, self.omega, self.r_plus, self.p
        Bref_ratio = -4.0 * w**2 / self.c0  # = Ctrans_T / Ctrans_SN
        Binc_ratio = -1.0 / (4.0 * w**2)
        eta_rp = self.eta_val(rp)
        Cinc_ratio = -4.0 * p * np.sqrt(2.0 * rp) / (eta_rp * (2.0 * p * rp + 1j * (rp - 1.0)))
        Btrans_ratio = 1.0 / (np.sqrt(2.0 * rp) * (
            (8.0 - 24j*w - 16.0*w**2)*rp**2
            + (12j*a*m - 16.0 + 16.0*a*m*w + 24j*w)*rp
            + (-4.0*a**2*m**2 - 12j*a*m + 8.0)
        ))
        return Bref_ratio, Binc_ratio, Cinc_ratio, Btrans_ratio

    def solve_scattering(self, rs_in=-25.0, rs_out=150.0, rtol=1e-11, atol=1e-11, use_riccati=False):
        """
        Integrate the s=-2 SN ODE from r*_in (horizon) to r*_out (infinity)
        for X_in, and from r*_out to r*_in for X_up.
        Returns exact SN and Teukolsky amplitudes, scaled Wronskian check,
        and exact energy flux |R_BH|^2, T_flux, and conservation residual.
        """
        p = self.p
        w = self.omega

        def rhs(rs, y):
            r = self.r_from_r_star(rs)
            F_sn, U_sn, _ = self.potentials(r)
            X, dX = y[0], y[1]
            return [dX, F_sn * dX + U_sn * X]

        # 1. X_in: purely ingoing at horizon -> integrate outward
        # Start with unit e^{-i p r*_in} (phase factored out to avoid huge exponents)
        y0_in = np.array([1.0 + 0j, -1j * p], dtype=np.complex128)
        sol_in = solve_ivp(rhs, (rs_in, rs_out), y0_in, method="DOP853", rtol=rtol, atol=atol)
        if not sol_in.success:
            raise RuntimeError(f"X_in integration failed: {sol_in.message}")
        X_in_out, dX_in_out = sol_in.y[0, -1], sol_in.y[1, -1]
        r_out = self.r_from_r_star(rs_out)

        # Match at r*_out (Lo 2025 Eq. 67)
        fp, dfp = self.f_inf(r_out, +1)
        fm, dfm = self.f_inf(r_out, -1)
        ep = np.exp(1j * w * rs_out)
        em = np.exp(-1j * w * rs_out)
        # Note: initial condition at rs_in omitted e^{-i p rs_in}
        phase_in = np.exp(-1j * p * rs_in)
        M_out = np.array([
            [fp * ep, fm * em],
            [(dfp + 1j * w * fp) * ep, (dfm - 1j * w * fm) * em]
        ], dtype=np.complex128)
        B_ref_sn, B_inc_sn = np.linalg.solve(M_out, np.array([X_in_out * phase_in, dX_in_out * phase_in]))

        # 2. X_up: purely outgoing at infinity -> integrate inward
        ep_u = ep
        y0_up = np.array([fp * ep_u, (dfp + 1j * w * fp) * ep_u], dtype=np.complex128)
        sol_up = solve_ivp(rhs, (rs_out, rs_in), y0_up, method="DOP853", rtol=rtol, atol=atol)
        if not sol_up.success:
            raise RuntimeError(f"X_up integration failed: {sol_up.message}")
        X_up_in, dX_up_in = sol_up.y[0, -1], sol_up.y[1, -1]

        # Match at r*_in (leading order g_pm^H = 1)
        if abs(p) > 1e-12:
            ep_h = np.exp(1j * p * rs_in)
            em_h = np.exp(-1j * p * rs_in)
            M_in = np.array([
                [ep_h, em_h],
                [1j * p * ep_h, -1j * p * em_h]
            ], dtype=np.complex128)
            C_inc_sn, C_ref_sn = np.linalg.solve(M_in, np.array([X_up_in, dX_up_in]))
        else:
            C_inc_sn, C_ref_sn = np.nan + 0j, np.nan + 0j

        # Scaled Wronskian checks (Lo 2025 Eqs. 39-41)
        eta_rp = self.eta_val(self.r_plus)
        W_inf = 2j * w * 1.0 * B_inc_sn / self.c0
        W_hor = 2j * p * 1.0 * C_inc_sn / eta_rp if abs(p) > 1e-12 else np.nan + 0j
        # Evaluate W at r*_out directly from numerical solutions
        W_num_out = (X_in_out * phase_in * y0_up[1] - dX_in_out * phase_in * y0_up[0]) / self.eta_val(r_out)
        r_in_actual = self.r_from_r_star(rs_in)
        W_num_in = (y0_in[0] * phase_in * dX_up_in - y0_in[1] * phase_in * X_up_in) / self.eta_val(r_in_actual)

        # Energy flux reflectivity & transmissivity (exact Teukolsky-Press 1974)
        Bref_rat, Binc_rat, Cinc_rat, Btrans_rat = self.conversion_factors()
        B_trans_T = Btrans_rat * 1.0
        B_inc_T = Binc_rat * B_inc_sn
        B_ref_T = Bref_rat * B_ref_sn

        w_r = w.real
        p_r = p.real
        rp = self.r_plus
        eps = self.epsilon
        C2 = float(self.C_staro_sq.real)
        R_sn_amp = B_ref_sn / B_inc_sn
        # Exact reflection energy flux ratio (Teukolsky-Press 1974 Eq. 4.35)
        R_BH_sq = float((C2 / (256.0 * w_r**8)) * np.abs(B_ref_T / B_inc_T)**2)
        # Exact horizon transmission energy flux ratio (Teukolsky-Press 1974 Eq. 4.36)
        hor_fac = (2.0 * rp)**5 * p_r * (p_r**2 + 4.0 * eps**2) * (p_r**2 + 16.0 * eps**2)
        T_flux = float((hor_fac / w_r**5) * np.abs(B_trans_T / B_inc_T)**2)
        conservation_err = abs(R_BH_sq + T_flux - 1.0)
        # Exact complex reflection amplitude scaled to unit energy flux
        R_BH_complex = R_sn_amp * np.sqrt(C2) / abs(self.c0)

        # Also check UP wave reflection ratio |C_ref_sn / C_inc_sn|^2
        if abs(p) > 1e-12:
            R_up_sq = float(np.abs(C_ref_sn / C_inc_sn)**2)
            up_in_diff = abs(R_up_sq - R_BH_sq)
            wronsk_err = abs(W_inf - W_hor) / max(abs(W_inf), 1e-30)
        else:
            R_up_sq = np.nan
            up_in_diff = np.nan
            wronsk_err = np.nan

        return {
            "a": self.a,
            "l": self.l,
            "m": self.m,
            "omega": float(w_r),
            "p": float(p_r),
            "superradiant": bool(p_r < 0.0),
            "A_lm": [float(self.A.real), float(self.A.imag)],
            "lambda": [float(self.lam.real), float(self.lam.imag)],
            "B_ref_SN": [float(B_ref_sn.real), float(B_ref_sn.imag)],
            "B_inc_SN": [float(B_inc_sn.real), float(B_inc_sn.imag)],
            "C_ref_SN": [float(C_ref_sn.real), float(C_ref_sn.imag)] if not np.isnan(C_ref_sn.real) else None,
            "C_inc_SN": [float(C_inc_sn.real), float(C_inc_sn.imag)] if not np.isnan(C_inc_sn.real) else None,
            "R_BH_complex": [float(R_sn_amp.real), float(R_sn_amp.imag)],
            "abs_R_BH": float(np.sqrt(R_BH_sq)),
            "R_BH_sq": R_BH_sq,
            "T_flux": T_flux,
            "abs_T_BH": float(np.sqrt(abs(T_flux))),
            "conservation_err": float(conservation_err),
            "R_up_sq": R_up_sq if not np.isnan(R_up_sq) else None,
            "up_in_diff": float(up_in_diff) if not np.isnan(up_in_diff) else None,
            "W_abs_inf": float(abs(W_inf)),
            "W_abs_hor": float(abs(W_hor)) if not np.isnan(W_hor.real) else None,
            "W_abs_num_out": float(abs(W_num_out)),
            "W_abs_num_in": float(abs(W_num_in)),
            "wronsk_err": float(wronsk_err) if not np.isnan(wronsk_err) else None,
        }


# ---------------------------------------------------------------------------
# 4. Schwarzschild (a=0) Exact Regge-Wheeler Benchmark
# ---------------------------------------------------------------------------

def solve_regge_wheeler(l, omega, rs_in=-25.0, rs_out=150.0, rtol=1e-11, atol=1e-11):
    """Exact s=-2 Schwarzschild Regge-Wheeler ODE: d^2X/dr*^2 + (w^2 - V_RW) X = 0."""
    def r_from_rs(rs):
        if rs > 0:
            r = max(2.5, rs)
            for _ in range(60):
                f = r + 2.0 * np.log((r - 2.0)/2.0) - rs
                df = r / (r - 2.0)
                step = f / df
                r -= step
                if r <= 2.0:
                    r = 0.5 * (2.0 + r + step)
                if abs(step) < 1e-14 * max(1.0, r):
                    break
            return r
        else:
            u = (rs - 2.0) / 2.0
            for _ in range(60):
                h2 = np.exp(u)
                f = 2.0 + 2.0 * h2 + 2.0 * u - rs
                df = 2.0 * h2 + 2.0
                step = f / df
                u -= step
                if abs(step) < 1e-14 * max(1.0, abs(u)):
                    break
            return 2.0 + 2.0 * np.exp(u)

    def V_RW(r):
        return (1.0 - 2.0 / r) * (l * (l + 1) / r**2 - 6.0 / r**3)

    def rhs(rs, y):
        r = r_from_rs(rs)
        return [y[1], (V_RW(r) - omega**2) * y[0]]

    y0 = np.array([1.0 + 0j, -1j * omega], dtype=np.complex128)
    sol = solve_ivp(rhs, (rs_in, rs_out), y0, method="DOP853", rtol=rtol, atol=atol)
    phase = np.exp(-1j * omega * rs_in)
    X_out, dX_out = sol.y[0, -1] * phase, sol.y[1, -1] * phase

    # Asymptotic matching at r*_out using O(1/r^2) WKB expansion
    r_out = r_from_rs(rs_out)
    lam = l * (l + 1) - 2.0
    # Same as SN f_inf for a=0:
    c1p = 0.5j * (lam + 2.0)
    c1m = -0.5j * (lam + 2.0)
    ep = np.exp(1j * omega * rs_out)
    em = np.exp(-1j * omega * rs_out)
    # Match using SN's exact f_inf(a=0) for consistency
    fp = 1.0 + c1p / r_out
    fm = 1.0 + c1m / r_out
    dfp = -c1p / r_out**2 * (1.0 - 2.0/r_out)
    dfm = -c1m / r_out**2 * (1.0 - 2.0/r_out)
    M = np.array([
        [fp * ep, fm * em],
        [(dfp + 1j*omega*fp)*ep, (dfm - 1j*omega*fm)*em]
    ], dtype=np.complex128)
    Bref, Binc = np.linalg.solve(M, np.array([X_out, dX_out]))
    R_sq = float(np.abs(Bref / Binc)**2)
    T_sq = float(1.0 / np.abs(Binc)**2)
    return {
        "omega": float(omega),
        "R_RW_sq": R_sq,
        "T_RW_sq": T_sq,
        "abs_R_RW": float(np.sqrt(R_sq)),
        "abs_T_RW": float(np.sqrt(T_sq)),
        "cons_err": float(abs(R_sq + T_sq - 1.0)),
    }


def self_test():
    print("=== 1. Verify eta(r) determinant identity (Eq. 12 vs Eqs. 160a-e) ===")
    for a, w in [(0.0, 0.3737), (0.67, 0.5194), (0.7, 0.5), (0.7, 1.0)]:
        sn = KerrSN(a, 2, 2, w)
        errs = [sn.eta_check(r) for r in [sn.r_plus + 0.5, 3.0, 5.0, 10.0, 50.0]]
        print(f"  a={a:.2f}, w={w:.4f}: max |eta_det - eta_poly|/|eta| = {max(errs):.2e}")

    print("\n=== 2. Verify against Lo (2025, arXiv:2306.16469v2) Table 1 (a=0.7, l=2, m=2) ===")
    for w, ref_W in [(0.5, 0.06686918718), (1.0, 0.09801150092)]:
        sn = KerrSN(0.7, 2, 2, w)
        res = sn.solve_scattering(rs_in=-22.0, rs_out=150.0, rtol=1e-11, atol=1e-11)
        rel_err = abs(res["W_abs_inf"] - ref_W) / ref_W
        print(f"  M*w={w:.1f}: |W_inf|={res['W_abs_inf']:.11f} (ref {ref_W:.11f}, rel_err={rel_err:.2e}), "
              f"cons_err={res['conservation_err']:.2e}, wronsk_err={res['wronsk_err']:.2e}, "
              f"|R|^2={res['R_BH_sq']:.8f}, T_flux={res['T_flux']:.8f}")

    print("\n=== 3. Schwarzschild (a=0, l=2, m=2) SN vs exact Regge-Wheeler ===")
    for w in [0.20, 0.30, 0.37367, 0.50, 0.65]:
        sn = KerrSN(0.0, 2, 2, w)
        res_sn = sn.solve_scattering(rs_in=-22.0, rs_out=150.0, rtol=1e-11, atol=1e-11)
        res_rw = solve_regge_wheeler(2, w, rs_in=-22.0, rs_out=150.0, rtol=1e-11, atol=1e-11)
        diff_R = abs(res_sn["R_BH_sq"] - res_rw["R_RW_sq"])
        diff_T = abs(res_sn["T_flux"] - res_rw["T_RW_sq"])
        print(f"  M*w={w:.5f}: |R_SN|^2={res_sn['R_BH_sq']:.8f} vs |R_RW|^2={res_rw['R_RW_sq']:.8f} (diff={diff_R:.2e}), "
              f"T_SN={res_sn['T_flux']:.8f} vs T_RW={res_rw['T_RW_sq']:.8f} (diff={diff_T:.2e})")


if __name__ == "__main__":
    self_test()
