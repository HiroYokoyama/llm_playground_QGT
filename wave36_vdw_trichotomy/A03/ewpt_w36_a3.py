#!/usr/bin/env python3
"""
Wave 36 Track A3:
Exact 1-loop daisy-resummed (Arnold-Espinosa) finite-temperature effective potential,
first-order EWPT (T_c, T_n via 3D bounce S_3/T = 140 with path deformation),
stochastic GW spectrum (sound waves + bubble collisions + turbulence),
LISA / DECIGO / BBO SNRs, and HL-LHC / FCC-ee collider observables
for S_W35 with soft Z2-breaking delta V = mu_3 phi |H|^2.
"""

import json
import csv
import math
import time
import numpy as np
from scipy import integrate, interpolate, optimize

# ---------------------------------------------------------------------------
# Standard Model physical constants (GeV unless noted)
# ---------------------------------------------------------------------------
V_EW = 246.22          # Higgs VEV
M_H = 125.10           # SM-like Higgs mass
M_W = 80.379           # W boson mass
M_Z = 91.1876          # Z boson mass
M_T = 172.76           # Top quark pole mass (MSbar ~ 163, use 172.76 standard EWPT)

G_SU2 = 2.0 * M_W / V_EW
G_U1 = 2.0 * math.sqrt(M_Z**2 - M_W**2) / V_EW
Y_TOP = math.sqrt(2.0) * M_T / V_EW
G_STAR = 106.75        # SM relativistic d.o.f. (note: +1 if M_phi <= T)
LAMBDA_SM = M_H**2 / (2.0 * V_EW**2)
Q_REN = V_EW           # MSbar renormalization scale

# ---------------------------------------------------------------------------
# Precompute exact thermal functions J_B(y^2) and J_F(y^2) as splines
# ---------------------------------------------------------------------------
def _j_b_exact(x2):
    """Exact real part of J_B(y^2) = int_0^inf dx x^2 ln(1 - exp(-sqrt(x^2 + y^2)))."""
    if x2 >= 0.0:
        if x2 > 400.0:
            return 0.0
        def integrand(x):
            arg = math.sqrt(x * x + x2)
            if arg > 500.0:
                return 0.0
            return x * x * math.log(-math.expm1(-arg))
        val, _ = integrate.quad(integrand, 0.0, max(35.0, math.sqrt(x2) + 25.0),
                                epsabs=1e-11, epsrel=1e-9, limit=200)
        return val
    else:
        # Real part for tachyonic y^2 < 0: analytic continuation
        # For x^2 + y^2 < 0, Re[ln(1 - e^{-i sqrt(|x^2+y^2|)})] = ln(2 sin(sqrt(|x^2+y^2|)/2))
        a = math.sqrt(-x2)
        def integrand1(x):
            r = math.sqrt(max(0.0, -x2 - x * x))
            s = abs(math.sin(0.5 * r))
            if s < 1e-15:
                return 0.0
            return x * x * math.log(2.0 * s)
        def integrand2(x):
            arg = math.sqrt(max(0.0, x * x + x2))
            if arg > 500.0:
                return 0.0
            if arg < 1e-15:
                return 0.0
            return x * x * math.log(-math.expm1(-arg))
        v1, _ = integrate.quad(integrand1, 0.0, a, epsabs=1e-9, epsrel=1e-7, limit=200)
        v2, _ = integrate.quad(integrand2, a, a + 30.0, epsabs=1e-9, epsrel=1e-7, limit=200)
        return v1 + v2

def _j_f_exact(x2):
    """Exact real part of J_F(y^2) = int_0^inf dx x^2 ln(1 + exp(-sqrt(x^2 + y^2)))."""
    if x2 >= 0.0:
        if x2 > 400.0:
            return 0.0
        def integrand(x):
            arg = math.sqrt(x * x + x2)
            if arg > 500.0:
                return 0.0
            return x * x * math.log1p(math.exp(-arg))
        val, _ = integrate.quad(integrand, 0.0, max(35.0, math.sqrt(x2) + 25.0),
                                epsabs=1e-11, epsrel=1e-9, limit=200)
        return val
    else:
        a = math.sqrt(-x2)
        def integrand1(x):
            r = math.sqrt(max(0.0, -x2 - x * x))
            c = abs(math.cos(0.5 * r))
            if c < 1e-15:
                return 0.0
            return x * x * math.log(2.0 * c)
        def integrand2(x):
            arg = math.sqrt(max(0.0, x * x + x2))
            if arg > 500.0:
                return 0.0
            return x * x * math.log1p(math.exp(-arg))
        v1, _ = integrate.quad(integrand1, 0.0, a, epsabs=1e-9, epsrel=1e-7, limit=200)
        v2, _ = integrate.quad(integrand2, a, a + 30.0, epsabs=1e-9, epsrel=1e-7, limit=200)
        return v1 + v2

def build_thermal_splines():
    # Fine grid covering negative and positive y^2
    neg = -np.geomspace(1e-3, 10.0, 60)[::-1]
    pos_small = np.linspace(0.0, 2.0, 80)
    pos_mid = np.linspace(2.0, 20.0, 90)[1:]
    pos_large = np.geomspace(20.0, 400.0, 60)[1:]
    grid = np.concatenate([neg, pos_small, pos_mid, pos_large])
    jb_vals = np.array([_j_b_exact(float(x)) for x in grid])
    jf_vals = np.array([_j_f_exact(float(x)) for x in grid])
    jb_spline = interpolate.CubicSpline(grid, jb_vals, extrapolate=False)
    jf_spline = interpolate.CubicSpline(grid, jf_vals, extrapolate=False)
    return jb_spline, jf_spline

print("Building exact thermal integral splines J_B(y^2), J_F(y^2)...")
t0 = time.time()
JB_SPLINE, JF_SPLINE = build_thermal_splines()
print(f"Splines built in {time.time() - t0:.2f} s. Check J_B(0)={JB_SPLINE(0):.6f} (exact {-math.pi**4/45:.6f}), J_F(0)={JF_SPLINE(0):.6f} (exact {7*math.pi**4/360:.6f})")

def JB(x2):
    """Vectorized J_B(y^2)."""
    x2_arr = np.asarray(x2, dtype=float)
    scalar = x2_arr.ndim == 0
    x2_c = np.clip(x2_arr, -10.0, 400.0)
    out = np.where(x2_arr >= 400.0, 0.0, JB_SPLINE(x2_c))
    return float(out) if scalar else out

def JF(x2):
    """Vectorized J_F(y^2)."""
    x2_arr = np.asarray(x2, dtype=float)
    scalar = x2_arr.ndim == 0
    x2_c = np.clip(x2_arr, -10.0, 400.0)
    out = np.where(x2_arr >= 400.0, 0.0, JF_SPLINE(x2_c))
    return float(out) if scalar else out

# ---------------------------------------------------------------------------
# S_W35 Model Class
# ---------------------------------------------------------------------------
class SW35Model:
    """
    Tree-level potential:
      V_tree(h, phi) = -(mu_H^2/2) h^2 + (lam_H/4) h^4
                     + (m_phi^2/2) phi^2 + (lam_Hp/4) h^2 phi^2
                     + (lam_p/4) phi^4 + (mu_3/2) phi h^2 + (mu_1/3) phi^3
    """
    def __init__(self, M_phi, lam_Hp, mu_3, lam_p=0.2, mu_1=0.0, branch='small_vphi'):
        self.M_phi = float(M_phi)
        self.lam_Hp = float(lam_Hp)
        self.mu_3 = float(mu_3)
        self.lam_p = float(lam_p)
        self.mu_1 = float(mu_1)
        self.v = V_EW
        self.M_h = M_H
        self.valid = False
        self.invalid_reason = ""
        self._solve_tree_matching(branch=branch)

    def _solve_tree_matching(self, branch='small_vphi'):
        v = self.v
        mh2 = self.M_h**2
        mp2 = self.M_phi**2
        lhp = self.lam_Hp
        mu3 = self.mu_3
        lp = self.lam_p
        mu1 = self.mu_1

        if abs(mu3) < 1e-12 and abs(mu1) < 1e-12:
            # Exact Z2-symmetric limit: v_phi = 0, sin(theta) = 0
            self.v_phi = 0.0
            self.lam_H = mh2 / (2.0 * v**2)
            self.mu_H2 = self.lam_H * v**2
            self.m_phi2 = mp2 - 0.5 * lhp * v**2
            self.sin_theta = 0.0
            self.cos_theta = 1.0
            self._check_validity_and_colliders()
            return

        # Solve for (lam_H, m_phi2, v_phi) matching eigenvalues (mh2, mp2) and dV/dphi = 0
        # Eliminate mu_H2 = lam_H v^2 + 0.5 lhp v_phi^2 + mu3 v_phi
        # Initial guess assuming small v_phi: m_phi2 ~ mp2 - 0.5 lhp v^2, v_phi ~ -mu3 v^2 / (2 m_phi2 + lhp v^2)
        m2_est = mp2 - 0.5 * lhp * v**2
        vp_est = -0.5 * mu3 * v**2 / mp2 if abs(mp2) > 1.0 else -10.0
        lh_est = mh2 / (2.0 * v**2)

        def residuals(x):
            lh, mp_bare2, vp = x
            mhh2 = 2.0 * lh * v**2
            mhp2 = v * (lhp * vp + mu3)
            mpp2 = mp_bare2 + 0.5 * lhp * v**2 + 3.0 * lp * vp**2 + 2.0 * mu1 * vp
            tad_phi = mp_bare2 * vp + 0.5 * lhp * v**2 * vp + lp * vp**3 + 0.5 * mu3 * v**2 + mu1 * vp**2
            tr = mhh2 + mpp2
            det = mhh2 * mpp2 - mhp2**2
            return np.array([
                (tr - (mh2 + mp2)) / mp2,
                (det - mh2 * mp2) / (mh2 * mp2),
                tad_phi / (mp2 * max(abs(vp), 10.0))
            ])

        # Try a couple of starting guesses
        sol = optimize.root(residuals, [lh_est, m2_est, vp_est], method='hybr', tol=1e-12)
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-8:
            # Try scaled guesses
            for scale in [0.5, 1.5, 0.2, 2.0]:
                s2 = optimize.root(residuals, [lh_est, m2_est, vp_est * scale], method='hybr', tol=1e-12)
                if s2.success and np.max(np.abs(s2.fun)) < 1e-8:
                    sol = s2
                    break

        if not sol.success or np.max(np.abs(sol.fun)) > 1e-6:
            self.invalid_reason = "matching_failed"
            return

        lh, mp_bare2, vp = sol.x
        self.lam_H = float(lh)
        self.m_phi2 = float(mp_bare2)
        self.v_phi = float(vp)
        self.mu_H2 = float(lh * v**2 + 0.5 * lhp * vp**2 + mu3 * vp)

        # Compute mixing angle
        mhh2 = 2.0 * lh * v**2
        mhp2 = v * (lhp * vp + mu3)
        mpp2 = mp_bare2 + 0.5 * lhp * v**2 + 3.0 * lp * vp**2 + 2.0 * mu1 * vp
        # Eigenvalues check
        tr = mhh2 + mpp2
        disc = math.sqrt(max(0.0, (mpp2 - mhh2)**2 + 4.0 * mhp2**2))
        e1 = 0.5 * (tr - disc)
        e2 = 0.5 * (tr + disc)
        # Ensure mh is closer to e1 if M_phi > M_h, else e2
        if self.M_phi >= self.M_h:
            if abs(math.sqrt(max(0.0, e1)) - self.M_h) > 0.5:
                self.invalid_reason = "wrong_eigenvalue"
                return
            theta = 0.5 * math.atan2(2.0 * mhp2, mpp2 - mhh2)
        else:
            if abs(math.sqrt(max(0.0, e2)) - self.M_h) > 0.5:
                self.invalid_reason = "wrong_eigenvalue"
                return
            theta = 0.5 * math.atan2(2.0 * mhp2, mhh2 - mpp2)

        self.sin_theta = math.sin(theta)
        self.cos_theta = math.cos(theta)
        self._check_validity_and_colliders()

    def _check_validity_and_colliders(self):
        # 1. Bounded from below (tree level)
        if self.lam_H <= 0.0 or self.lam_p <= 0.0:
            self.invalid_reason = "unbounded_quartic"
            return
        if self.lam_Hp <= -2.0 * math.sqrt(self.lam_H * self.lam_p):
            self.invalid_reason = "bfb_violated"
            return
        # 2. Perturbativity (|lam_i| < 4 pi)
        if self.lam_H > 4.0 * math.pi or self.lam_p > 4.0 * math.pi or abs(self.lam_Hp) > 4.0 * math.pi:
            self.invalid_reason = "nonperturbative"
            return
        # 3. LHC mixing bound |sin theta| < 0.2
        if abs(self.sin_theta) >= 0.20:
            self.invalid_reason = f"sin_theta={self.sin_theta:.3f}>=0.2"
            return
        # 4. Check that (v, v_phi) is a deeper minimum at T=0 than (0, phi_0)
        v_ew = self.V_tree(self.v, self.v_phi)
        # Find stationary points at h=0: m_phi2 phi + mu_1 phi^2 + lam_p phi^3 = 0
        roots_phi = [0.0]
        if abs(self.mu_1) > 1e-12:
            disc = self.mu_1**2 - 4.0 * self.lam_p * self.m_phi2
            if disc >= 0:
                roots_phi.append((-self.mu_1 + math.sqrt(disc)) / (2.0 * self.lam_p))
                roots_phi.append((-self.mu_1 - math.sqrt(disc)) / (2.0 * self.lam_p))
        elif self.m_phi2 < 0.0:
            r = math.sqrt(-self.m_phi2 / self.lam_p)
            roots_phi.extend([r, -r])
        for rp in roots_phi:
            if self.V_tree(0.0, rp) < v_ew - 1e-3:
                self.invalid_reason = "false_ew_vacuum_T0"
                return

        # Compute exact tree-level Higgs trilinear coupling lambda_hhh
        # Mass eigenstate h_phys = c_theta (h - v) - s_theta (phi - v_phi)
        # Verify: d/dh_phys = c_theta d/dh - s_theta d/dphi
        c, s = self.cos_theta, self.sin_theta
        v, vp = self.v, self.v_phi
        # If M_phi >= M_h, h_phys corresponds to smaller eigenvalue (theta from mpp2 - mhh2)
        V_hhh = 6.0 * self.lam_H * v
        V_hhp = self.lam_Hp * vp + self.mu_3
        V_hpp = self.lam_Hp * v
        V_ppp = 6.0 * self.lam_p * vp + 2.0 * self.mu_1
        # Check sign of rotation: for M^2 = [[mhh2, mhp2],[mhp2, mpp2]],
        # eigenvector of e1 = c^2 mhh2 + s^2 mpp2 - 2 s c mhp2 is (c, -s) when tan(2t)=2mhp2/(mpp2-mhh2)
        lam_hhh = (c**3 * V_hhh - 3.0 * c**2 * s * V_hhp
                   + 3.0 * c * s**2 * V_hpp - s**3 * V_ppp)
        lam_hhh_sm = 3.0 * self.M_h**2 / self.v
        self.kappa_lambda = lam_hhh / lam_hhh_sm
        self.delta_kappa_lambda = self.kappa_lambda - 1.0
        # FCC-ee sigma_Zh shift (tree-level mixing)
        self.delta_sigma_Zh = -(self.sin_theta**2)
        # 1-loop estimate for Zh cross section shift (order of magnitude check, Englert & McCullough 2013)
        # delta sigma_Zh^(1-loop) ~ -lam_Hp^2 v^2 / (32 pi^2 M_phi^2) * f(M_h^2/4 M_phi^2)
        self.delta_sigma_Zh_1loop_est = -(self.lam_Hp**2 * self.v**2) / (32.0 * math.pi**2 * self.M_phi**2)

        # 1-loop Coleman-Weinberg contribution to kappa_lambda (for Z2 symmetric / small mixing)
        # delta kappa_lambda^(1-loop, phi) = lam_Hp^3 v^4 / (12 pi^2 M_h^2 M_phi^2) (exact threshold-free approx)
        self.delta_kappa_lambda_1loop_phi = (self.lam_Hp**3 * self.v**4) / (
            12.0 * math.pi**2 * self.M_h**2 * self.M_phi**2
        )
        self.delta_kappa_lambda_tot = self.delta_kappa_lambda + self.delta_kappa_lambda_1loop_phi

        self.valid = True

    def V_tree(self, h, phi):
        return (
            -0.5 * self.mu_H2 * h**2
            + 0.25 * self.lam_H * h**4
            + 0.5 * self.m_phi2 * phi**2
            + 0.25 * self.lam_Hp * h**2 * phi**2
            + 0.25 * self.lam_p * phi**4
            + 0.5 * self.mu_3 * phi * h**2
            + (self.mu_1 / 3.0) * phi**3
        )

    def _masses_and_thermal(self, h, phi, T):
        """Return field-dependent masses^2 and Debye-resummed thermal masses^2."""
        h2 = h * h
        phi2 = phi * phi
        T2 = T * T

        # Gauge bosons (T=0)
        mW2 = 0.25 * G_SU2**2 * h2
        mZ2 = 0.25 * (G_SU2**2 + G_U1**2) * h2

        # Top quark
        mt2 = 0.5 * Y_TOP**2 * h2

        # Goldstone bosons
        mG2 = -self.mu_H2 + self.lam_H * h2 + 0.5 * self.lam_Hp * phi2 + self.mu_3 * phi

        # CP-even scalar Hessian (T=0)
        Mhh = -self.mu_H2 + 3.0 * self.lam_H * h2 + 0.5 * self.lam_Hp * phi2 + self.mu_3 * phi
        Mhp = h * (self.lam_Hp * phi + self.mu_3)
        Mpp = self.m_phi2 + 0.5 * self.lam_Hp * h2 + 3.0 * self.lam_p * phi2 + 2.0 * self.mu_1 * phi
        tr = Mhh + Mpp
        disc = np.sqrt(np.maximum(0.0, (Mpp - Mhh)**2 + 4.0 * Mhp**2))
        m1_2 = 0.5 * (tr - disc)
        m2_2 = 0.5 * (tr + disc)

        if T <= 0.0:
            return mW2, mZ2, mt2, mG2, m1_2, m2_2, None

        # Debye thermal masses (Arnold-Espinosa)
        Pi_W = (11.0 / 6.0) * G_SU2**2 * T2
        Pi_B = (11.0 / 6.0) * G_U1**2 * T2
        Pi_H = (3.0 / 16.0 * G_SU2**2 + 1.0 / 16.0 * G_U1**2
                + 0.25 * Y_TOP**2 + 0.5 * self.lam_H + (1.0 / 24.0) * self.lam_Hp) * T2
        Pi_phi = ((1.0 / 6.0) * self.lam_Hp + 0.25 * self.lam_p) * T2

        # Longitudinal W_L, Z_L, gamma_L
        MWL2 = mW2 + Pi_W
        # 2x2 (W3_L, B_L) matrix
        a = 0.25 * G_SU2**2 * h2 + Pi_W
        d = 0.25 * G_U1**2 * h2 + Pi_B
        b = -0.25 * G_SU2 * G_U1 * h2
        tr_g = a + d
        disc_g = np.sqrt(np.maximum(0.0, (a - d)**2 + 4.0 * b**2))
        MZL2 = 0.5 * (tr_g + disc_g)
        MgammaL2 = 0.5 * (tr_g - disc_g)

        # Thermal Goldstones & CP-even scalars
        MG2 = mG2 + Pi_H
        Mhh_T = Mhh + Pi_H
        Mpp_T = Mpp + Pi_phi
        tr_s = Mhh_T + Mpp_T
        disc_s = np.sqrt(np.maximum(0.0, (Mpp_T - Mhh_T)**2 + 4.0 * Mhp**2))
        M1_2 = 0.5 * (tr_s - disc_s)
        M2_2 = 0.5 * (tr_s + disc_s)

        return mW2, mZ2, mt2, mG2, m1_2, m2_2, (MWL2, MZL2, MgammaL2, MG2, M1_2, M2_2)

    @staticmethod
    def _cw_term(m2, c_i):
        m2_abs = np.abs(m2)
        with np.errstate(divide='ignore', invalid='ignore'):
            res = np.where(m2_abs < 1e-20, 0.0, m2 * m2 * (np.log(m2_abs / Q_REN**2) - c_i))
        return res

    def V_eff(self, h, phi, T):
        """Exact 1-loop Arnold-Espinosa daisy-resummed effective potential."""
        Vt = self.V_tree(h, phi)
        mW2, mZ2, mt2, mG2, m1_2, m2_2, therm = self._masses_and_thermal(h, phi, T)

        # 1-loop Coleman-Weinberg potential (MSbar, Q = v)
        pref = 1.0 / (64.0 * math.pi**2)
        V_cw = pref * (
            6.0 * self._cw_term(mW2, 5.0 / 6.0)
            + 3.0 * self._cw_term(mZ2, 5.0 / 6.0)
            - 12.0 * self._cw_term(mt2, 1.5)
            + 3.0 * self._cw_term(mG2, 1.5)
            + 1.0 * self._cw_term(m1_2, 1.5)
            + 1.0 * self._cw_term(m2_2, 1.5)
        )

        if T <= 1e-6:
            return Vt + V_cw

        T2 = T * T
        T4 = T2 * T2
        V_T = (T4 / (2.0 * math.pi**2)) * (
            6.0 * JB(mW2 / T2)
            + 3.0 * JB(mZ2 / T2)
            + 3.0 * JB(mG2 / T2)
            + 1.0 * JB(m1_2 / T2)
            + 1.0 * JB(m2_2 / T2)
            - 12.0 * JF(mt2 / T2)
        )

        # Arnold-Espinosa daisy ring contribution
        MWL2, MZL2, MgammaL2, MG2, M1_2, M2_2 = therm
        def _p32(x):
            return np.power(np.maximum(0.0, x), 1.5)

        V_daisy = -(T / (12.0 * math.pi)) * (
            2.0 * (_p32(MWL2) - _p32(mW2))
            + 1.0 * (_p32(MZL2) - _p32(mZ2))
            + 1.0 * _p32(MgammaL2)
            + 3.0 * (_p32(MG2) - _p32(mG2))
            + 1.0 * (_p32(M1_2) - _p32(m1_2))
            + 1.0 * (_p32(M2_2) - _p32(m2_2))
        )

        return Vt + V_cw + V_T + V_daisy

    def V_eff_sub(self, h, phi, T):
        """Potential relative to (0, 0) at temperature T (for numerical convenience)."""
        return self.V_eff(h, phi, T) - self.V_eff(0.0, 0.0, T)

    def find_minima_at_T(self, T):
        """Find symmetric (h ~ 0) and broken (h > 20 GeV) local minima at temperature T."""
        # Symmetric minimum: search along h=0
        phi_range = np.linspace(-max(600.0, 2.0 * abs(self.v_phi) + 300.0),
                                max(600.0, 2.0 * abs(self.v_phi) + 300.0), 81)
        v_sym_grid = self.V_eff(np.zeros_like(phi_range), phi_range, T)
        idx_s = int(np.argmin(v_sym_grid))
        phi_s0 = float(phi_range[idx_s])
        res_s = optimize.minimize(
            lambda p: self.V_eff(0.0, p[0], T), [phi_s0],
            method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4}
        )
        sym_min = (0.0, float(res_s.x[0]), float(res_s.fun))

        # Broken minimum: coarse 2D grid in h in [25, 340], phi around v_phi
        h_grid = np.linspace(30.0, 320.0, 25)
        p_lo = min(-250.0, self.v_phi - 200.0)
        p_hi = max(250.0, self.v_phi + 200.0)
        p_grid = np.linspace(p_lo, p_hi, 25)
        HH, PP = np.meshgrid(h_grid, p_grid, indexing='ij')
        VV = self.V_eff(HH, PP, T)
        bi = np.unravel_index(int(np.argmin(VV)), VV.shape)
        hb0, pb0 = float(HH[bi]), float(PP[bi])

        res_b = optimize.minimize(
            lambda x: self.V_eff(x[0], x[1], T), [hb0, pb0],
            bounds=[(0.0, 450.0), (p_lo - 200.0, p_hi + 200.0)],
            method='L-BFGS-B'
        )
        brk_min = (float(res_b.x[0]), float(res_b.x[1]), float(res_b.fun))
        return sym_min, brk_min


# ---------------------------------------------------------------------------
# Exact 1D Shooting Solver + Multi-Field Path Deformation for S_3(T)
# ---------------------------------------------------------------------------
def _shoot_1d(V_func, s_false, s_true, n_iter=45):
    """
    Solve s''(r) + (2/r) s'(r) = dV/ds with s'(0)=0, s(inf)=s_false
    using exact RK4 overshoot/undershoot shooting.
    Returns (S_3, r_arr, s_arr, ds_arr) or (None, ...).
    """
    L = abs(s_true - s_false)
    if L < 1.0:
        return None, None, None, None
    sgn = 1.0 if s_true > s_false else -1.0

    # Sample potential on fine 1D grid for fast interpolation & derivative
    s_grid = np.linspace(min(s_false, s_true) - 0.1 * L, max(s_false, s_true) + 0.1 * L, 400)
    v_grid = np.array([V_func(float(s)) for s in s_grid])
    v_false = float(V_func(s_false))
    v_grid -= v_false
    v_spl = interpolate.CubicSpline(s_grid, v_grid)
    dv_spl = v_spl.derivative(1)
    d2v_spl = v_spl.derivative(2)

    # Check there is a barrier between s_false and s_true
    seg = np.linspace(s_false, s_true, 100)
    v_seg = v_spl(seg)
    if np.max(v_seg) <= 1e-4 * max(1.0, abs(v_spl(s_true))):
        return None, None, None, None

    # Find barrier peak location
    i_bar = int(np.argmax(v_seg))
    s_bar = float(seg[i_bar])

    # Estimate typical mass scale sqrt(V''(s_false)) for step size
    m_eff = math.sqrt(max(1.0, abs(float(d2v_spl(s_false)))))
    dr = 0.02 / m_eff
    r_max = 18.0 / m_eff

    # Bracket initial field value s_0 between s_bar and s_true
    # (for thin-wall, s_0 is exponentially close to s_true, so parameterize by x = log(delta))
    def integrate_shot(s0):
        r = 1e-4 / m_eff
        s = s0
        # Taylor expansion near r=0: s(r) = s0 + (1/6) V'(s0) r^2
        dv0 = float(dv_spl(s0))
        s += (1.0 / 6.0) * dv0 * r * r
        ds = (1.0 / 3.0) * dv0 * r
        rs = [0.0, r]
        ss = [s0, s]
        dss = [0.0, ds]
        n_steps = int(r_max / dr)
        s_lo = min(s_false, s_true) - 0.1 * L
        s_hi = max(s_false, s_true) + 0.1 * L
        for _ in range(n_steps):
            def f(rr, y1, y2):
                return y2, float(dv_spl(y1)) - (2.0 / rr) * y2
            k1a, k1b = f(r, s, ds)
            k2a, k2b = f(r + 0.5 * dr, s + 0.5 * dr * k1a, ds + 0.5 * dr * k1b)
            k3a, k3b = f(r + 0.5 * dr, s + 0.5 * dr * k2a, ds + 0.5 * dr * k2b)
            k4a, k4b = f(r + dr, s + dr * k3a, ds + dr * k3b)
            s_new = s + (dr / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)
            ds_new = ds + (dr / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)
            r_new = r + dr
            # Check overshoot: crossed s_false
            if sgn * (s_new - s_false) < 0.0:
                return 1, np.array(rs), np.array(ss), np.array(dss)
            # Check undershoot: turned back toward s_true before reaching s_false
            if sgn * ds_new > 0.0 and sgn * (s_new - s_false) > 0.01 * L:
                return -1, np.array(rs), np.array(ss), np.array(dss)
            if s_new < s_lo or s_new > s_hi:
                return (1 if sgn * (s_new - s_false) < 0 else -1), np.array(rs), np.array(ss), np.array(dss)
            r, s, ds = r_new, s_new, ds_new
            rs.append(r)
            ss.append(s)
            dss.append(ds)
        return (-1 if sgn * (s - s_false) > 0.05 * L else 0), np.array(rs), np.array(ss), np.array(dss)

    # Bisection in u = ln((s_true - s0)/sgn / L) so thin-wall is resolved effortlessly
    u_lo = -22.0   # very close to s_true (overshoot)
    u_hi = math.log(max(1e-4, abs(s_true - s_bar) / L))  # near barrier (undershoot)

    # Verify endpoints
    s0_lo = s_true - sgn * L * math.exp(u_lo)
    s0_hi = s_true - sgn * L * math.exp(u_hi)
    res_lo, rs, ss, dss = integrate_shot(s0_lo)
    if res_lo != 1:
        # Even very close to s_true undershoots (may be slightly deeper or barrier too flat)
        return None, None, None, None
    res_hi, _, _, _ = integrate_shot(s0_hi)
    if res_hi != -1:
        # Try closer to false vacuum
        u_hi = math.log(0.98)

    best = (rs, ss, dss)
    for _ in range(n_iter):
        u_mid = 0.5 * (u_lo + u_hi)
        s0_mid = s_true - sgn * L * math.exp(u_mid)
        status, rs, ss, dss = integrate_shot(s0_mid)
        best = (rs, ss, dss)
        if status == 1:
            u_lo = u_mid
        elif status == -1:
            u_hi = u_mid
        else:
            break
        if abs(u_hi - u_lo) < 1e-4:
            break

    rs, ss, dss = best
    # Compute 3D Euclidean action S_3 = 4 pi int r^2 dr [0.5 (ds/dr)^2 + V(s) - V_false]
    vs = np.array([float(v_spl(float(x))) for x in ss])
    integrand = 4.0 * math.pi * rs**2 * (0.5 * dss**2 + vs)
    S3 = float(np.trapezoid(integrand, rs))
    return S3, rs, ss, dss


def compute_bounce_S3(model, T, sym_min, brk_min, deform_steps=3):
    """
    Compute 3D Euclidean bounce action S_3(T) for 2-field potential V_eff(h, phi, T)
    using 1D shooting + perpendicular path deformation (CosmoTransitions method).
    """
    p_false = np.array([sym_min[0], sym_min[1]], dtype=float)
    p_true = np.array([brk_min[0], brk_min[1]], dtype=float)
    if brk_min[2] >= sym_min[2]:
        return None, None

    # Initialize straight-line path parameterized by arc length s in [0, L]
    n_pts = 41
    vec = p_true - p_false
    L = float(np.linalg.norm(vec))
    if L < 5.0:
        return None, None
    ts = np.linspace(0.0, 1.0, n_pts)
    pts = np.outer(1.0 - ts, p_false) + np.outer(ts, p_true)

    def path_arclength(path):
        diffs = np.diff(path, axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        return s

    best_S3 = None
    for it in range(deform_steps + 1):
        s_arr = path_arclength(pts)
        L_tot = float(s_arr[-1])
        hx_spl = interpolate.CubicSpline(s_arr, pts[:, 0])
        px_spl = interpolate.CubicSpline(s_arr, pts[:, 1])

        def V_1d(s):
            return float(model.V_eff(float(hx_spl(s)), float(px_spl(s)), T))

        S3, r_sol, s_sol, ds_sol = _shoot_1d(V_1d, 0.0, L_tot)
        if S3 is None or S3 <= 0.0 or not math.isfinite(S3):
            break
        if best_S3 is None or S3 < best_S3:
            best_S3 = S3

        if it == deform_steps:
            break

        # Perform perpendicular path deformation on interior points
        # N(s) = (d^2 path/ds^2) * (ds/dr)^2 - grad_perp V
        ds_dr_spl = interpolate.interp1d(
            s_sol, np.abs(ds_sol), kind='linear', bounds_error=False, fill_value=0.0
        )
        # Finite-difference gradient of V_eff
        eps = 0.25
        dh = hx_spl.derivative(1)(s_arr)
        dp = px_spl.derivative(1)(s_arr)
        d2h = hx_spl.derivative(2)(s_arr)
        d2p = px_spl.derivative(2)(s_arr)
        new_pts = pts.copy()
        step_size = 0.15
        max_shift = 0.05 * L_tot
        for k in range(1, n_pts - 1):
            t_vec = np.array([dh[k], dp[k]])
            tn = np.linalg.norm(t_vec)
            if tn < 1e-12:
                continue
            t_hat = t_vec / tn
            n_hat = np.array([-t_hat[1], t_hat[0]])
            hk, pk = pts[k, 0], pts[k, 1]
            # grad V
            gx = (model.V_eff(hk + eps, pk, T) - model.V_eff(hk - eps, pk, T)) / (2.0 * eps)
            gy = (model.V_eff(hk, pk + eps, T) - model.V_eff(hk, pk - eps, T)) / (2.0 * eps)
            grad_perp = gx * n_hat[0] + gy * n_hat[1]
            # curvature term
            d2p_vec = np.array([d2h[k], d2p[k]])
            k_perp = np.dot(d2p_vec, n_hat)
            kin = float(ds_dr_spl(s_arr[k]))**2
            # Normal force (positive moves toward -grad_perp + kin * k_perp)
            F_n = kin * k_perp - grad_perp
            # Normalize by typical scale to avoid overshooting
            scale = max(1.0, abs(grad_perp) + abs(kin * k_perp) + 1e4)
            delta = step_size * max_shift * (F_n / scale)
            new_pts[k] = pts[k] + delta * n_hat
            # Keep h >= 0
            new_pts[k, 0] = max(0.0, new_pts[k, 0])
        pts = new_pts

    return best_S3, L


# ---------------------------------------------------------------------------
# Phase Transition Analyzer (T_c, T_n, alpha, beta/H_*, v_n/T_n)
# ---------------------------------------------------------------------------
def analyze_ewpt(model, fast_scan=False):
    if not model.valid:
        return None

    # 1. Scan T in [40, 260] GeV to find critical temperature T_c
    T_grid = np.linspace(45.0, 250.0, 42)
    dV_list = []
    min_list = []
    for T in T_grid:
        sym_m, brk_m = model.find_minima_at_T(float(T))
        dV = brk_m[2] - sym_m[2]  # < 0 when broken phase is deeper
        dV_list.append(dV)
        min_list.append((sym_m, brk_m))

    # Look for sign change from dV < 0 (low T) to dV > 0 (high T)
    idx_c = None
    for i in range(len(T_grid) - 1):
        if dV_list[i] <= 0.0 and dV_list[i + 1] > 0.0:
            # Verify broken phase is actually displaced from symmetric phase
            hb = min_list[i][1][0]
            if hb > 20.0:
                idx_c = i
                break
    if idx_c is None:
        return {'has_fopt': False, 'reason': 'no_Tc_or_crossover'}

    # Refine T_c via brentq
    def dV_func(T):
        sm, bm = model.find_minima_at_T(float(T))
        return bm[2] - sm[2]

    try:
        T_c = float(optimize.brentq(dV_func, float(T_grid[idx_c]), float(T_grid[idx_c + 1]), xtol=0.05))
    except ValueError:
        T_c = float(0.5 * (T_grid[idx_c] + T_grid[idx_c + 1]))

    sym_c, brk_c = model.find_minima_at_T(T_c)
    v_c = brk_c[0]
    vc_Tc = v_c / T_c
    if vc_Tc < 0.35 or v_c < 20.0:
        return {'has_fopt': False, 'reason': f'weak_or_2nd_order(vc/Tc={vc_Tc:.2f})', 'T_c': T_c, 'vc_Tc': vc_Tc}

    if fast_scan:
        return {
            'has_fopt': True,
            'T_c': T_c,
            'v_c': v_c,
            'vc_Tc': vc_Tc,
            'phi_sym_c': sym_c[1],
            'phi_brk_c': brk_c[1],
        }

    # 2. Scan T below T_c to find nucleation temperature T_n where S_3(T_n)/T_n = 140
    target = 140.0
    T_scan = np.linspace(T_c - 1.0, max(30.0, T_c - 90.0), 30)
    prev_T, prev_val = None, None
    T_n = None
    bracket = None
    s3_samples = []

    for T in T_scan:
        T = float(T)
        sm, bm = model.find_minima_at_T(T)
        if bm[2] >= sm[2]:
            continue
        S3, _ = compute_bounce_S3(model, T, sm, bm, deform_steps=1)
        if S3 is None:
            continue
        s3_T = S3 / T
        s3_samples.append((T, s3_T))
        if prev_val is not None and prev_val > target and s3_T <= target:
            bracket = (T, prev_T)  # T < prev_T
            break
        if s3_T <= target and prev_val is None:
            # Already nucleated right below T_c
            bracket = (T, T_c - 0.1)
            break
        prev_T, prev_val = T, s3_T

    if bracket is None:
        return {
            'has_fopt': True,
            'nucleated': False,
            'reason': 'supercooled_no_Tn' if s3_samples else 'no_bounce_found',
            'T_c': T_c,
            'v_c': v_c,
            'vc_Tc': vc_Tc,
            'min_S3_T': min((x[1] for x in s3_samples), default=None),
        }

    # Refine T_n using exact bounce with path deformation
    def s3_over_T_minus_140(T, deform=2):
        sm, bm = model.find_minima_at_T(float(T))
        S3, _ = compute_bounce_S3(model, float(T), sm, bm, deform_steps=deform)
        if S3 is None:
            return 1e6
        return (S3 / float(T)) - target

    try:
        T_n = float(optimize.brentq(lambda T: s3_over_T_minus_140(T, deform=2),
                                    bracket[0], bracket[1], xtol=0.05, maxiter=20))
    except ValueError:
        T_n = float(0.5 * (bracket[0] + bracket[1]))

    sym_n, brk_n = model.find_minima_at_T(T_n)
    v_n = brk_n[0]
    vn_Tn = v_n / T_n

    # Compute exact beta/H_* = T_n * d(S_3/T)/dT |_{T_n}
    dT = max(0.05, 0.003 * T_n)
    T_p = min(T_c - 0.05, T_n + dT)
    T_m = max(10.0, T_n - dT)
    sm_p, bm_p = model.find_minima_at_T(T_p)
    sm_m, bm_m = model.find_minima_at_T(T_m)
    S3_p, _ = compute_bounce_S3(model, T_p, sm_p, bm_p, deform_steps=2)
    S3_m, _ = compute_bounce_S3(model, T_m, sm_m, bm_m, deform_steps=2)
    if S3_p is not None and S3_m is not None:
        dS3T_dT = ((S3_p / T_p) - (S3_m / T_m)) / (T_p - T_m)
        beta_H = float(T_n * dS3T_dT)
    else:
        beta_H = float('nan')

    # Compute exact alpha_PT = (1/rho_rad) * [Delta V - (T/4) d(Delta V)/dT]
    dV_n = sym_n[2] - brk_n[2]  # positive (false - true)
    dV_p = sm_p[2] - bm_p[2]
    dV_m = sm_m[2] - bm_m[2]
    d_dV_dT = (dV_p - dV_m) / (T_p - T_m)
    rho_rad = (math.pi**2 / 30.0) * G_STAR * T_n**4
    alpha = float((dV_n - 0.25 * T_n * d_dV_dT) / rho_rad)
    # Latent heat trace anomaly alternative (check)
    alpha_latent = float((dV_n - T_n * d_dV_dT) / rho_rad)

    # Check S3(T_n)/T_n value for verification
    S3_n, _ = compute_bounce_S3(model, T_n, sym_n, brk_n, deform_steps=3)
    s3_Tn_check = (S3_n / T_n) if S3_n is not None else float('nan')

    return {
        'has_fopt': True,
        'nucleated': True,
        'T_c': T_c,
        'v_c': v_c,
        'vc_Tc': vc_Tc,
        'T_n': T_n,
        'v_n': v_n,
        'vn_Tn': vn_Tn,
        'phi_sym_n': sym_n[1],
        'phi_brk_n': brk_n[1],
        'S3_Tn': s3_Tn_check,
        'alpha': alpha,
        'alpha_latent': alpha_latent,
        'beta_H': beta_H,
    }


# ---------------------------------------------------------------------------
# Stochastic Gravitational Wave Spectrum & Detector SNRs
# ---------------------------------------------------------------------------
def omega_gw_spectrum(f, T_n, alpha, beta_H, v_w=0.95, g_star=G_STAR, eps_turb=0.05, kappa_phi=0.0):
    """
    Compute stochastic GW spectrum Omega_GW(f) h^2 = Omega_sw + Omega_col + Omega_turb
    (Caprini et al. 2016/2020, Guo et al. 2020 lifetime suppression).
    """
    if alpha <= 0.0 or beta_H <= 0.0 or not math.isfinite(beta_H):
        z = np.zeros_like(f)
        return z, z, z, z

    # Sound wave efficiency (Espinosa et al. 2010, v_w -> 1 limit)
    kappa_sw = alpha / (0.73 + 0.083 * math.sqrt(alpha) + alpha)
    kappa_turb = eps_turb * kappa_sw
    alpha_fac = alpha / (1.0 + alpha)
    g_fac = (100.0 / g_star)**(1.0 / 3.0)
    g_fac_f = (g_star / 100.0)**(1.0 / 6.0)

    # 1. Sound waves with finite-lifetime suppression Upsilon
    f_sw = 1.9e-5 * (1.0 / v_w) * beta_H * (T_n / 100.0) * g_fac_f
    U_f = math.sqrt(0.75 * kappa_sw * alpha_fac)
    tau_sw_H = ((8.0 * math.pi)**(1.0 / 3.0) * v_w) / (beta_H * max(U_f, 1e-12))
    upsilon = 1.0 - 1.0 / math.sqrt(1.0 + 2.0 * tau_sw_H)
    r_sw = f / f_sw
    S_sw = (r_sw**3) * (7.0 / (4.0 + 3.0 * r_sw**2))**3.5
    Om_sw = 2.65e-6 * (1.0 / beta_H) * (kappa_sw * alpha_fac)**2 * g_fac * v_w * S_sw * upsilon

    # 2. Bubble collisions (envelope approximation)
    if kappa_phi > 0.0:
        f_col = 1.65e-5 * (0.62 / (1.8 - 0.1 * v_w + v_w**2)) * beta_H * (T_n / 100.0) * g_fac_f
        r_col = f / f_col
        S_col = (3.8 * r_col**2.8) / (1.0 + 2.8 * r_col**3.8)
        Om_col = 1.67e-5 * (1.0 / beta_H)**2 * (kappa_phi * alpha_fac)**2 * g_fac * (0.11 * v_w**3 / (0.42 + v_w**2)) * S_col
    else:
        Om_col = np.zeros_like(f)

    # 3. MHD Turbulence
    f_turb = 2.7e-5 * (1.0 / v_w) * beta_H * (T_n / 100.0) * g_fac_f
    h_star = 1.65e-5 * (T_n / 100.0) * g_fac_f
    r_turb = f / f_turb
    S_turb = (r_turb**3) / ((1.0 + r_turb)**(11.0 / 3.0) * (1.0 + 8.0 * math.pi * f / h_star))
    Om_turb = 3.35e-4 * (1.0 / beta_H) * (kappa_turb * alpha_fac)**1.5 * g_fac * v_w * S_turb

    Om_tot = Om_sw + Om_col + Om_turb
    return Om_tot, Om_sw, Om_col, Om_turb


def lisa_noise_omega_h2(f):
    """LISA SciRD analytical noise curve Omega_noise(f) h^2 (Robson-Cornish-Liu 2019 / Caprini+2020)."""
    L = 2.5e9  # m
    c = 2.99792458e8
    f_star = c / (2.0 * math.pi * L)  # 19.09 mHz
    P_oms = (1.5e-11)**2 * (1.0 + (2.0e-3 / f)**4)
    P_acc = (3.0e-15)**2 * (1.0 + (0.4e-3 / f)**2) * (1.0 + (f / 8.0e-3)**4)
    S_n = (10.0 / (3.0 * L**2)) * (
        P_oms + 2.0 * (1.0 + np.cos(f / f_star)**2) * P_acc / (2.0 * math.pi * f)**4
    ) * (1.0 + 0.6 * (f / f_star)**2)
    # Include galactic confusion binary foreground (4 yr)
    A = 9.0e-45
    alpha_c, beta_c, kappa_c, gamma_c, f_k = 0.171, 292.0, 1020.0, 1680.0, 0.00215
    S_c = A * f**(-7.0 / 3.0) * np.exp(-f**alpha_c + beta_c * f * np.sin(kappa_c * f)) * (
        1.0 + np.tanh(gamma_c * (f_k - f))
    )
    S_tot = S_n + S_c
    H0_h = 3.24077929e-18  # H0 / h in s^-1 (100 km/s/Mpc)
    return (4.0 * math.pi**2 / (3.0 * H0_h**2)) * f**3 * S_tot


def decigo_noise_omega_h2(f):
    """DECIGO analytical noise curve Omega_noise(f) h^2 (Yagi & Seto 2011)."""
    fp = 7.36
    S_h = (
        7.05e-48 * (1.0 + (f / fp)**2)
        + 4.8e-51 * f**(-4) / (1.0 + (f / fp)**2)
        + 5.33e-52 * f**(-4)
    )
    H0_h = 3.24077929e-18
    return (4.0 * math.pi**2 / (3.0 * H0_h**2)) * f**3 * S_h


def bbo_noise_omega_h2(f):
    """BBO analytical noise curve Omega_noise(f) h^2 (Yagi & Seto 2011)."""
    S_h = 2.0e-49 * f**2 + 4.58e-49 + 1.26e-52 * f**(-4)
    H0_h = 3.24077929e-18
    return (4.0 * math.pi**2 / (3.0 * H0_h**2)) * f**3 * S_h


def compute_snrs(T_n, alpha, beta_H, v_w=0.95, T_obs_yr=4.0, lisa_duty=0.75):
    """Compute exact 4-yr SNRs for LISA, DECIGO, and BBO."""
    sec_yr = 3.15576e7
    # LISA: 1e-5 to 1 Hz (effective 3 yr with 0.75 duty cycle, also report 4 yr)
    f_lisa = np.geomspace(1e-5, 1.0, 1000)
    om_lisa, _, _, _ = omega_gw_spectrum(f_lisa, T_n, alpha, beta_H, v_w=v_w)
    sn_lisa = lisa_noise_omega_h2(f_lisa)
    snr_lisa_4yr = float(np.sqrt(T_obs_yr * sec_yr * np.trapezoid((om_lisa / sn_lisa)**2, f_lisa)))
    snr_lisa_eff = float(snr_lisa_4yr * math.sqrt(lisa_duty))

    # DECIGO: 1e-3 to 100 Hz
    f_dec = np.geomspace(1e-3, 100.0, 1000)
    om_dec, _, _, _ = omega_gw_spectrum(f_dec, T_n, alpha, beta_H, v_w=v_w)
    sn_dec = decigo_noise_omega_h2(f_dec)
    snr_dec = float(np.sqrt(T_obs_yr * sec_yr * np.trapezoid((om_dec / sn_dec)**2, f_dec)))

    # BBO: 1e-3 to 100 Hz
    om_bbo = om_dec
    sn_bbo = bbo_noise_omega_h2(f_dec)
    snr_bbo = float(np.sqrt(T_obs_yr * sec_yr * np.trapezoid((om_bbo / sn_bbo)**2, f_dec)))

    # Peak GW amplitude & frequency
    f_all = np.geomspace(1e-5, 100.0, 2000)
    om_all, om_sw, om_col, om_turb = omega_gw_spectrum(f_all, T_n, alpha, beta_H, v_w=v_w)
    idx_pk = int(np.argmax(om_all))
    f_peak = float(f_all[idx_pk])
    om_peak = float(om_all[idx_pk])

    return {
        'f_peak_Hz': f_peak,
        'Omega_peak_h2': om_peak,
        'Omega_sw_peak_h2': float(np.max(om_sw)),
        'Omega_turb_peak_h2': float(np.max(om_turb)),
        'SNR_LISA_4yr': snr_lisa_4yr,
        'SNR_LISA_3yr_eff': snr_lisa_eff,
        'SNR_DECIGO_4yr': snr_dec,
        'SNR_BBO_4yr': snr_bbo,
    }


def main():
    print("\n=== WAVE 36 TRACK A3: S_W35 EWPT, GW & COLLIDER SCAN ===\n")

    # 1. Verify Z2-symmetric SM limit
    sm_check = SW35Model(M_phi=500.0, lam_Hp=0.0, mu_3=0.0, lam_p=0.2)
    print(f"SM limit check: valid={sm_check.valid}, sin_theta={sm_check.sin_theta:.6f}, "
          f"delta_kappa_lam={sm_check.delta_kappa_lambda:.6f}, lam_H={sm_check.lam_H:.6f}")

    # 2. Systematic grid scan over M_phi in [100, 1500], lam_Hp in [0.30, 0.70], mu_3 in [0, 850]
    M_phi_grid = [150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500]
    lam_Hp_grid = [0.30, 0.45, 0.60, 0.70]
    mu_3_grid = [0.0, 10.0, 50.0, 100.0, 200.0, 400.0, 850.0]

    # Phase 1: Map validity (|sin theta| < 0.2, T=0 vacuum stability) + collider observables
    grid_results = []
    n_valid = 0
    for mp in M_phi_grid:
        for lhp in lam_Hp_grid:
            for mu3 in mu_3_grid:
                m = SW35Model(M_phi=mp, lam_Hp=lhp, mu_3=mu3, lam_p=0.2)
                row = {
                    'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': 0.2,
                    'valid': m.valid, 'invalid_reason': m.invalid_reason,
                }
                if m.valid:
                    n_valid += 1
                    row.update({
                        'v_phi': m.v_phi,
                        'sin_theta': m.sin_theta,
                        'delta_kappa_lam_tree': m.delta_kappa_lambda,
                        'delta_kappa_lam_1loop_phi': m.delta_kappa_lambda_1loop_phi,
                        'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
                        'delta_sigma_Zh_tree': m.delta_sigma_Zh,
                        'delta_sigma_Zh_1loop_est': m.delta_sigma_Zh_1loop_est,
                    })
                grid_results.append(row)

    print(f"Grid scan: {len(grid_results)} points total, {n_valid} pass T=0 stability & |sin(theta)| < 0.2.")

    # Save full validity & collider grid to CSV
    with open('/working_dir/c_95e26e162b7204d5/sw35_collider_grid.csv', 'w', newline='') as f:
        keys = ['M_phi', 'lam_Hp', 'mu_3', 'lam_p', 'valid', 'invalid_reason',
                'v_phi', 'sin_theta', 'delta_kappa_lam_tree', 'delta_kappa_lam_1loop_phi',
                'delta_kappa_lam_tot', 'delta_sigma_Zh_tree', 'delta_sigma_Zh_1loop_est']
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in grid_results:
            w.writerow(r)

    # 3. Fast EWPT scan (T_c, v_c/T_c) across valid points with selected mu_3
    print("\n--- Fast EWPT Critical Temperature Scan (mu_3 = 0, 10, 50, 100, 200 GeV) ---")
    fast_fopt = []
    for mp in [150, 200, 250, 300, 400, 500, 750, 1000, 1500]:
        for lhp in [0.30, 0.50, 0.70]:
            for mu3 in [0.0, 10.0, 50.0, 100.0, 200.0]:
                m = SW35Model(M_phi=mp, lam_Hp=lhp, mu_3=mu3, lam_p=0.2)
                if not m.valid:
                    continue
                res = analyze_ewpt(m, fast_scan=True)
                if res and res.get('has_fopt') and res.get('vc_Tc', 0) >= 0.5:
                    res.update({
                        'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3,
                        'sin_theta': m.sin_theta,
                        'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
                        'delta_sigma_Zh_tree': m.delta_sigma_Zh,
                    })
                    fast_fopt.append(res)
                    print(f"  M_phi={mp:4d}, lam_Hp={lhp:.2f}, mu_3={mu3:5.1f} | "
                          f"T_c={res['T_c']:6.2f} GeV, v_c/T_c={res['vc_Tc']:.3f}, "
                          f"sin_th={m.sin_theta:+.4f}, dk_lam={m.delta_kappa_lambda_tot:+.4f}")

    # 4. Full exact 3D bounce action S_3(T)/T = 140 & GW SNR for key benchmarks
    print("\n--- Exact 3D Bounce (S_3/T = 140) & GW Spectrum Benchmarks ---")
    benchmarks = [
        # (label, M_phi, lam_Hp, mu_3, lam_p)
        ("BM1_Z2_300",   300.0, 0.70,   0.0, 0.2),
        ("BM2_Z2_350",   350.0, 0.70,   0.0, 0.2),
        ("BM3_Z2_250",   250.0, 0.60,   0.0, 0.2),
        ("BM4_Z2_400",   400.0, 0.70,   0.0, 0.2),
        ("BM5_Z2_500",   500.0, 0.70,   0.0, 0.2),
        ("BM6_Z2_1000", 1000.0, 0.70,   0.0, 0.2),
        ("BM7_sZ2_300a", 300.0, 0.70,  10.0, 0.2),
        ("BM8_sZ2_300b", 300.0, 0.70,  30.0, 0.2),
        ("BM9_sZ2_300c", 300.0, 0.70,  50.0, 0.2),
        ("BM10_sZ2_250", 250.0, 0.70,  20.0, 0.2),
        ("BM11_sZ2_400", 400.0, 0.70,  50.0, 0.2),
        ("BM12_sZ2_150", 150.0, 0.50,  10.0, 0.2),
        ("BM13_sZ2_1000",1000.0,0.70, 100.0, 0.2),
        ("BM14_sZ2_1000b",1000.0,0.70,850.0, 0.2),
    ]

    bm_results = []
    for label, mp, lhp, mu3, lp in benchmarks:
        m = SW35Model(M_phi=mp, lam_Hp=lhp, mu_3=mu3, lam_p=lp)
        entry = {
            'label': label, 'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': lp,
            'valid': m.valid, 'invalid_reason': m.invalid_reason,
        }
        if not m.valid:
            print(f"[{label}] INVALID: {m.invalid_reason}")
            bm_results.append(entry)
            continue

        entry.update({
            'v_phi': m.v_phi,
            'm_phi2_bare': m.m_phi2,
            'lam_H': m.lam_H,
            'sin_theta': m.sin_theta,
            'delta_kappa_lam_tree': m.delta_kappa_lambda,
            'delta_kappa_lam_1loop_phi': m.delta_kappa_lambda_1loop_phi,
            'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
            'delta_sigma_Zh_tree': m.delta_sigma_Zh,
            'delta_sigma_Zh_1loop_est': m.delta_sigma_Zh_1loop_est,
        })

        ew = analyze_ewpt(m, fast_scan=False)
        entry['ewpt'] = ew
        if ew and ew.get('nucleated'):
            gw = compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.95)
            entry['gw_vw095'] = gw
            gw06 = compute_snrs(ew['T_n'], ew['alpha'], ew['beta_H'], v_w=0.60)
            entry['gw_vw060'] = gw06
            print(f"[{label}] FOPT NUCLEATED | T_c={ew['T_c']:.2f}, T_n={ew['T_n']:.2f}, "
                  f"v_n/T_n={ew['vn_Tn']:.3f}, alpha={ew['alpha']:.4f}, beta/H={ew['beta_H']:.1f} | "
                  f"S3/T={ew['S3_Tn']:.1f} | "
                  f"Om_pk={gw['Omega_peak_h2']:.2e} @ {gw['f_peak_Hz']:.2e} Hz | "
                  f"SNR LISA={gw['SNR_LISA_4yr']:.2f}, DECIGO={gw['SNR_DECIGO_4yr']:.2e}, BBO={gw['SNR_BBO_4yr']:.2e}")
        else:
            print(f"[{label}] NO NUCLEATION: {ew}")
        bm_results.append(entry)

    # Save full JSON report
    out_json = {
        'model': 'S_W35 with soft Z2-breaking delta V = mu_3 phi |H|^2',
        'constants': {
            'v_EW': V_EW, 'M_h': M_H, 'M_W': M_W, 'M_Z': M_Z, 'M_t': M_T,
            'g_star': G_STAR, 'Q_ren': Q_REN,
        },
        'grid_summary': {
            'total_points': len(grid_results),
            'valid_points': n_valid,
            'fast_fopt_points': fast_fopt,
        },
        'benchmarks': bm_results,
    }
    with open('/working_dir/c_95e26e162b7204d5/sw35_ewpt_gw_results.json', 'w') as f:
        json.dump(out_json, f, indent=2)

    print("\nSaved results to sw35_ewpt_gw_results.json and sw35_collider_grid.csv.")

if __name__ == '__main__':
    main()
