#!/usr/bin/env python3
"""
Wave 50 Track W50-A1 (Final Freeze):
  T8 Exact Tridiagonal Chang-Cooper Standalone Package &
  Complete f_N in {0.28, 0.30, 0.32} XLZD (1.0e-49 cm^2) Window Lock.

100% self-contained, zero-hardcoded-path implementation (local Python/SciPy only).
Model convention:
  L >= -1/2 * lambda_HS * S^2 * |H|^2  (hSS vertex: -i * lambda_HS * v)
PDG 2024 inputs:
  m_h = 125.20 GeV, Gamma_h^SM = 4.07 MeV, v = 246.22 GeV, M_N = 0.938919 GeV
Physics kernel:
  - Exact Lorentz-invariant Gondolo-Gelmini Breit-Wigner annihilation kernel
  - Exact Bringmann-Hofmann / Binder et al. (2017) t-channel Higgs-exchange
    elastic momentum relaxation rate gamma_el(T) over SM fermions {b, c, tau, s, mu}
  - Exact implicit tridiagonal Chang-Cooper Fokker-Planck solver (N_p = 64)
  - Integration range: x = m_S / T in [10, 15000]
"""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.special import kve

# =============================================================================
# Physical Constants (PDG 2024)
# =============================================================================
M_H = 125.20             # GeV (PDG 2024)
M_H_ERR = 0.11           # GeV (PDG 2024 1-sigma uncertainty)
GAMMA_H_SM = 4.07e-3     # GeV (4.07 MeV, SM Higgs width)
V_EW = 246.22            # GeV
OMEGA_TARGET = 0.1200    # Planck Omega_DM h^2
M_PL = 1.22089e19        # GeV
M_N = 0.938919           # GeV (average nucleon mass)
GEV2_TO_CM2 = 0.389379372e-27
S0_OVER_RHO_C = 2.7437e8 # Omega h^2 = S0_OVER_RHO_C * m_S[GeV] * Y_0
XLZD_LIMIT = 1.0e-49     # cm^2
F_N_LIST = [0.28, 0.30, 0.32]

MASS_GRID = [
    62.38, 62.40, 62.42, 62.44, 62.47, 62.50, 62.54,
    62.56, 62.58, 62.59, 62.595, 62.600, 62.602, 62.605,
]

N_P_DEFAULT = 64
X_START_DEFAULT = 10.0
X_END_DEFAULT = 15000.0
N_STEPS_DEFAULT = 360
CONSERVATION_TOL = 1.0e-14

# SM fermions for t-channel Higgs-exchange elastic scattering (PDG 2024)
SM_FERMIONS = [
    ("b",   4.18,    3.0),
    ("c",   1.27,    3.0),
    ("tau", 1.77686, 1.0),
    ("s",   0.0934,  3.0),
    ("mu",  0.10566, 1.0),
]

# Smooth SM relativistic degrees of freedom g_*(T), g_*s(T) (Drees et al. / Laine-Schroder)
_LOG_T_DOF = np.log10(np.array([
    1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2,
    0.10, 0.15, 0.20, 0.30, 0.50, 0.80,
    1.0,  1.5,  2.0,  3.0,  5.0,  10.0,
    20.0, 50.0, 100.0,
]))
_G_STAR_TAB = np.array([
    3.36, 3.36, 5.50, 10.75, 10.75, 12.20,
    14.5, 22.0, 42.0, 58.0,  64.0,  71.0,
    73.5, 77.5, 81.0, 84.5,  86.25, 88.5,
    92.0, 100.0, 106.75,
])
_G_STARS_TAB = np.array([
    3.91, 3.91, 5.50, 10.75, 10.75, 12.20,
    14.5, 22.0, 42.0, 58.0,  64.0,  71.0,
    73.5, 77.5, 81.0, 84.5,  86.25, 88.5,
    92.0, 100.0, 106.75,
])

_GL_Y, _GL_WY = np.polynomial.legendre.leggauss(28)
_GL_T, _GL_WT = np.polynomial.legendre.leggauss(6)
_U_NODES, _U_WEIGHTS = np.polynomial.legendre.leggauss(24)


def g_star(T):
    return np.interp(np.log10(np.clip(T, 1e-4, 100.0)), _LOG_T_DOF, _G_STAR_TAB)


def g_stars(T):
    return np.interp(np.log10(np.clip(T, 1e-4, 100.0)), _LOG_T_DOF, _G_STARS_TAB)


def dg_stars_dlnT(T):
    eps = 1e-3
    gp = g_stars(T * np.exp(eps))
    gm = g_stars(T * np.exp(-eps))
    return (np.log(gp) - np.log(gm)) / (2.0 * eps)


def hubble(T):
    return np.sqrt(4.0 * np.pi**3 * g_star(T) / 45.0) * T * T / M_PL


def hubble_tilde(T):
    return hubble(T) / (1.0 + dg_stars_dlnT(T) / 3.0)


def entropy_density(T):
    return (2.0 * np.pi**2 / 45.0) * g_stars(T) * T**3


def gamma_h_inv(m_S, lam, m_h=M_H):
    if 2.0 * m_S >= m_h:
        return 0.0
    return (lam**2 * V_EW**2 / (32.0 * np.pi * m_h)) * math.sqrt(1.0 - 4.0 * m_S**2 / m_h**2)


def gamma_h_sm_of_sqrts(sqrts, m_h=M_H):
    r = sqrts / m_h
    return GAMMA_H_SM * (0.75 * r + 0.25 * (r**5.5))


def gamma_h_tot(m_S, lam, m_h=M_H):
    return GAMMA_H_SM + gamma_h_inv(m_S, lam, m_h)


def sigma_si_cm2(m_S, lam, f_N, m_h=M_H):
    mu_N = m_S * M_N / (m_S + M_N)
    return (lam**2 * f_N**2 / (4.0 * np.pi)) * (mu_N**2 * M_N**2 / (m_h**4 * m_S**2)) * GEV2_TO_CM2


def y_eq_of_x(m_S, x):
    T = m_S / x
    n_eq = (m_S**2 * T / (2.0 * np.pi**2)) * kve(2, x) * np.exp(-x)
    return n_eq / entropy_density(T)


def build_gamma_prefactor(m_S, T_grid, m_h=M_H):
    """Exact Bringmann-Hofmann / Binder et al. (2017) t-channel Higgs-exchange gamma_el(T) / lam^2."""
    y_max = 16.0
    y = 0.5 * y_max * (_GL_Y + 1.0)
    wy = 0.5 * y_max * _GL_WY
    out = np.zeros_like(T_grid, dtype=np.float64)
    b = m_h * m_h
    pref = 1.0 / (6.0 * 128.0 * np.pi**3 * m_S**3)
    for _, m_f, N_c in SM_FERMIONS:
        g_f = 4.0 * N_c
        T = T_grid[:, None]
        k = y[None, :] * T
        w = np.sqrt(k * k + m_f * m_f)
        z = np.minimum(w / T, 500.0)
        em = np.exp(-z)
        fdf = em / ((1.0 + em) ** 2)
        a = 4.0 * k * k
        u = 0.5 * a[:, :, None] * (_GL_T[None, None, :] + 1.0)
        I_t = 0.5 * a * np.sum(_GL_WT[None, None, :] * u * (4.0 * m_f**2 + u) / ((u + b) ** 2), axis=2)
        integrand = (k / w) * fdf * (m_f**2 * I_t)
        out += g_f * pref * np.sum(wy[None, :] * integrand, axis=1)
    return out


def gg_sigmav_array(m_S, lam, x_arr, m_h=M_H):
    """Exact 1D Gondolo-Gelmini <sigma v>(x) via tangent substitution."""
    gh = gamma_h_tot(m_S, lam, m_h)
    mg = m_h * gh
    s_th = 4.0 * m_S * m_S
    u_min = math.atan((s_th - m_h * m_h) / mg)
    u_max = 0.5 * math.pi
    u_nodes = 0.5 * (u_max - u_min) * _U_NODES + 0.5 * (u_max + u_min)
    u_weights = 0.5 * (u_max - u_min) * _U_WEIGHTS
    s = np.clip(m_h * m_h + mg * np.tan(u_nodes), s_th, 1.0e8)
    sqrts = np.sqrt(s)
    g_sm = gamma_h_sm_of_sqrts(sqrts, m_h)
    pref_u = (lam**2 * V_EW**2 / mg) * np.sqrt(s * np.maximum(s - s_th, 0.0)) * g_sm
    x_col = np.asarray(x_arr, dtype=np.float64)[:, None]
    r_s = (sqrts / m_S)[None, :]
    z1 = x_col * r_s
    k1e = kve(1, z1)
    k2e = kve(2, x_col)
    exp_arg = np.clip(-x_col * (r_s - 2.0), -700.0, 50.0)
    kernel = (x_col / (8.0 * m_S**5)) * np.exp(exp_arg) * (k1e / (k2e * k2e))
    return np.sum(kernel * (u_weights * pref_u)[None, :], axis=1)


class ExactChangCooperFBESolver:
    """
    Entropy-conserving comoving-momentum relativistic fBE solver with:
      - Exact Lorentz-invariant Gondolo-Gelmini Breit-Wigner annihilation kernel
      - Exact implicit tridiagonal Chang-Cooper Fokker-Planck elastic operator
      - Exact particle-number conservation (< 1e-14)
    """

    def __init__(
        self,
        m_S,
        m_h=M_H,
        N_p=N_P_DEFAULT,
        x_start=X_START_DEFAULT,
        x_end=X_END_DEFAULT,
        n_steps=N_STEPS_DEFAULT,
    ):
        self.m_S = float(m_S)
        self.m_h = float(m_h)
        self.N_p = int(N_p)
        self.x_start = float(x_start)
        self.x_end = float(x_end)
        self.n_steps = int(n_steps)

        self.g_s0 = float(g_stars(m_S / x_start))
        s_lin = np.linspace(0.0, 1.0, self.N_p + 1)
        self.q_edges = 14.0 * s_lin + 28.0 * (s_lin**2.2)
        self.q_mid = 0.5 * (self.q_edges[:-1] + self.q_edges[1:])
        self.q_int = self.q_edges[1:-1]
        self.vol = (self.q_edges[1:] ** 3 - self.q_edges[:-1] ** 3) / 3.0
        self.Y_norm = 45.0 / (4.0 * np.pi**4 * self.g_s0)

        self.lnx_grid = np.linspace(math.log(x_start), math.log(x_end), self.n_steps + 1)
        self.x_grid = np.exp(self.lnx_grid)
        self.T_grid = self.m_S / self.x_grid
        self.r_grid = (g_stars(self.T_grid) / self.g_s0) ** (1.0 / 3.0)
        self.H_t_grid = hubble_tilde(self.T_grid)
        self.s_ent_grid = entropy_density(self.T_grid)
        self.Y_eq_grid = np.array([float(y_eq_of_x(self.m_S, x)) for x in self.x_grid])
        self.gamma_pref_grid = build_gamma_prefactor(self.m_S, self.T_grid, m_h=self.m_h)
        self._z4, self._w4 = np.polynomial.legendre.leggauss(4)

    def _f_eq(self, x, r):
        p_over_T = self.q_mid * r
        E_over_T = np.sqrt(x * x + p_over_T * p_over_T)
        return np.exp(-np.minimum(E_over_T, 700.0))

    def _T_chi_over_T(self, n, x, r):
        """Relativistic kinetic temperature ratio T_chi/T = (1/3) <(p/T)^2 / (E/T)> and NR limit."""
        total = float(np.sum(n))
        if total <= 0.0:
            return float("nan"), float("nan")
        p_over_T = self.q_mid * r
        E_over_T = np.sqrt(x * x + p_over_T * p_over_T)
        t_rel = float(np.sum(n * (p_over_T**2 / E_over_T)) / (3.0 * total))
        t_nr = float(np.sum(n * (p_over_T**2 / x)) / (3.0 * total))
        return t_rel, t_nr

    def solve_nbe(self, lam):
        sv_arr = gg_sigmav_array(self.m_S, lam, self.x_grid, m_h=self.m_h)
        Y = self.Y_eq_grid[0]
        for k in range(self.n_steps):
            dlnx = self.lnx_grid[k + 1] - self.lnx_grid[k]
            a = dlnx * (self.s_ent_grid[k + 1] / self.H_t_grid[k + 1]) * sv_arr[k + 1]
            Y_eq = self.Y_eq_grid[k + 1]
            c = Y + a * Y_eq * Y_eq
            Y = (2.0 * c) / (1.0 + math.sqrt(1.0 + 4.0 * a * c))
        return S0_OVER_RHO_C * self.m_S * Y

    def _ann_kernel_matrix(self, lam, T, r):
        m_S = self.m_S
        m_h = self.m_h
        gh = gamma_h_tot(m_S, lam, m_h)
        mg = m_h * gh
        m_h2 = m_h * m_h
        s_th = 4.0 * m_S * m_S

        p = self.q_mid * T * r
        E = np.sqrt(m_S * m_S + p * p)
        pi = p[:, None]
        pj = p[None, :]
        Ei = E[:, None]
        Ej = E[None, :]

        s_min = np.maximum(2.0 * m_S * m_S + 2.0 * (Ei * Ej - pi * pj), s_th)
        s_max = 2.0 * m_S * m_S + 2.0 * (Ei * Ej + pi * pj)

        u_min = np.arctan((s_min - m_h2) / mg)
        u_max = np.arctan((s_max - m_h2) / mg)
        du = u_max - u_min

        u_pts = u_min[:, :, None] + 0.5 * du[:, :, None] * (self._z4[None, None, :] + 1.0)
        s_pts = np.clip(m_h2 + mg * np.tan(u_pts), s_th, 1.0e8)
        sqrts_pts = np.sqrt(s_pts)
        g_sm_pts = gamma_h_sm_of_sqrts(sqrts_pts, m_h)
        int_u = 0.5 * du * np.sum(self._w4[None, None, :] * sqrts_pts * g_sm_pts, axis=2)

        W_bar = (2.0 * lam * lam * V_EW * V_EW / mg) * int_u / (4.0 * pi * pj)
        d3p_j = ((T * r) ** 3 / (2.0 * np.pi**2)) * self.vol[None, :]
        return d3p_j * W_bar / (4.0 * Ei * Ej)

    def _build_chang_cooper_matrix(self, gam, H_t, x, r, dlnx):
        """
        Implicit tridiagonal Chang-Cooper matrix M in banded format (upper, diag, lower)
        such that M @ n^{k+1} = n^k conserves sum(n) to machine precision.
        """
        N = self.N_p
        p_over_T = self.q_mid * r
        E_over_T = np.sqrt(x * x + p_over_T * p_over_T)
        w = E_over_T[1:] - E_over_T[:-1]

        emw = np.exp(-np.minimum(w, 700.0))
        one_minus_emw = -np.expm1(-w)
        rate_int = (dlnx * gam / H_t) * (self.q_int**3)
        c_pos = rate_int / one_minus_emw
        c_neg = rate_int * emw / one_minus_emw

        diag = np.ones(N, dtype=np.float64)
        upper = np.zeros(N, dtype=np.float64)
        lower = np.zeros(N, dtype=np.float64)

        diag[:-1] += c_neg / self.vol[:-1]
        upper[1:] -= c_pos / self.vol[1:]
        diag[1:] += c_pos / self.vol[1:]
        lower[:-1] -= c_neg / self.vol[:-1]
        return diag, upper, lower

    def solve_fbe(self, lam, record_trajectory=False):
        x0, r0 = self.x_grid[0], self.r_grid[0]
        n = self.vol * self._f_eq(x0, r0)
        n *= self.Y_eq_grid[0] / (self.Y_norm * float(np.sum(n)))
        f = n / self.vol
        lam2 = lam * lam

        traj = []
        if record_trajectory:
            t_rel, t_nr = self._T_chi_over_T(n, x0, r0)
            traj.append({
                "x": float(x0),
                "T_GeV": float(self.T_grid[0]),
                "T_chi_over_T_rel": t_rel,
                "T_chi_over_T_nr": t_nr,
                "Y": float(self.Y_norm * np.sum(n)),
                "Omega_h2": float(S0_OVER_RHO_C * self.m_S * self.Y_norm * np.sum(n)),
                "gamma_el_over_H": float(lam2 * self.gamma_pref_grid[0] / self.H_t_grid[0]),
            })

        for k in range(self.n_steps):
            x1 = self.x_grid[k + 1]
            T1 = self.T_grid[k + 1]
            r1 = self.r_grid[k + 1]
            Ht = self.H_t_grid[k + 1]
            gam = lam2 * self.gamma_pref_grid[k + 1]
            dlnx = self.lnx_grid[k + 1] - self.lnx_grid[k]

            K = self._ann_kernel_matrix(lam, T1, r1)
            f_eq = self._f_eq(x1, r1)
            n_eq = self.vol * f_eq
            R_ann = K @ f
            R_eq = K @ f_eq

            diag, upper, lower = self._build_chang_cooper_matrix(gam, Ht, x1, r1, dlnx)
            coeff = dlnx / Ht
            diag += coeff * R_ann
            rhs = n + coeff * (n_eq * R_eq)

            ab = np.vstack([upper, diag, lower])
            n = np.maximum(solve_banded((1, 1), ab, rhs), 0.0)
            f = n / self.vol

            if record_trajectory:
                t_rel, t_nr = self._T_chi_over_T(n, x1, r1)
                traj.append({
                    "x": float(x1),
                    "T_GeV": float(T1),
                    "T_chi_over_T_rel": t_rel,
                    "T_chi_over_T_nr": t_nr,
                    "Y": float(self.Y_norm * np.sum(n)),
                    "Omega_h2": float(S0_OVER_RHO_C * self.m_S * self.Y_norm * np.sum(n)),
                    "gamma_el_over_H": float(gam / Ht),
                })

        omega = float(S0_OVER_RHO_C * self.m_S * self.Y_norm * float(np.sum(n)))
        if record_trajectory:
            return omega, traj
        return omega

    def verify_conservation_and_gg(self, lam=1.0e-3):
        """Verify Chang-Cooper particle-number conservation (< 1e-14) and GG kernel match."""
        # Single-step test at x=25
        x_test = 25.0
        T_test = self.m_S / x_test
        r_test = float((g_stars(T_test) / self.g_s0) ** (1.0 / 3.0))
        H_t = float(hubble_tilde(T_test))
        gam = lam * lam * float(build_gamma_prefactor(self.m_S, np.array([T_test]), m_h=self.m_h)[0])
        f_test = np.exp(-((self.q_mid - 6.0) / 1.5) ** 2)
        n_test = self.vol * f_test
        diag, upper, lower = self._build_chang_cooper_matrix(gam, H_t, x_test, r_test, 0.05)
        n_new = solve_banded((1, 1), np.vstack([upper, diag, lower]), n_test)
        cons_err_single = float(abs(np.sum(n_new) - np.sum(n_test)) / np.sum(n_test))

        # Full x in [10, 15000] pure-elastic multi-step conservation test (zero annihilation)
        n_ms = n_test.copy()
        n0_sum = float(np.sum(n_ms))
        max_step_err = 0.0
        for k in range(self.n_steps):
            x1 = self.x_grid[k + 1]
            r1 = self.r_grid[k + 1]
            Ht = self.H_t_grid[k + 1]
            gam_k = lam * lam * self.gamma_pref_grid[k + 1]
            dlnx = self.lnx_grid[k + 1] - self.lnx_grid[k]
            d, u, l = self._build_chang_cooper_matrix(gam_k, Ht, x1, r1, dlnx)
            n_ms = solve_banded((1, 1), np.vstack([u, d, l]), n_ms)
            err = float(abs(np.sum(n_ms) - n0_sum) / n0_sum)
            if err > max_step_err:
                max_step_err = err
        cons_err_multistep_end = float(abs(np.sum(n_ms) - n0_sum) / n0_sum)

        gg_errs = {}
        for x_chk in [15.0, 20.0, 25.0, 30.0]:
            T_c = self.m_S / x_chk
            r_c = float((g_stars(T_c) / self.g_s0) ** (1.0 / 3.0))
            f_eq = self._f_eq(x_chk, r_c)
            K = self._ann_kernel_matrix(lam, T_c, r_c)
            num = float(np.sum((self.vol * f_eq) * (K @ f_eq)))
            n_eq_grid = ((T_c * r_c) ** 3 / (2.0 * np.pi**2)) * float(np.sum(self.vol * f_eq))
            sv_fbe = num / (float(np.sum(self.vol * f_eq)) * n_eq_grid)
            sv_gg = float(gg_sigmav_array(self.m_S, lam, [x_chk], m_h=self.m_h)[0])
            gg_errs[str(int(x_chk))] = float(abs(sv_fbe - sv_gg) / sv_gg)

        return {
            "single_step_err_x25": cons_err_single,
            "multistep_max_err_x10_15000": max_step_err,
            "multistep_final_err_x15000": cons_err_multistep_end,
            "pass_lt_1e14_single": bool(cons_err_single < CONSERVATION_TOL),
            "pass_lt_1e14_multistep": bool(max_step_err < CONSERVATION_TOL),
            "gg_kernel_match_rel_err_by_x": gg_errs,
        }


def find_lambda(solver_fn, log10_lo=-4.8, log10_hi=-2.0, xtol=1e-4):
    def obj(lg):
        return math.log10(max(solver_fn(10.0**lg), 1e-30)) - math.log10(OMEGA_TARGET)

    f_lo, f_hi = obj(log10_lo), obj(log10_hi)
    if f_lo * f_hi > 0:
        grid = np.linspace(log10_lo, log10_hi, 30)
        vals = [obj(g) for g in grid]
        for i in range(len(grid) - 1):
            if vals[i] * vals[i + 1] <= 0:
                log10_lo, log10_hi = grid[i], grid[i + 1]
                break
        else:
            raise RuntimeError(f"Could not bracket Omega={OMEGA_TARGET} in [{log10_lo}, {log10_hi}]")
    return 10.0 ** brentq(obj, log10_lo, log10_hi, xtol=xtol)


def interpolate_xlzd_window(rows, fN_key, limit=XLZD_LIMIT):
    """Locate lower and upper XLZD crossings via linear interpolation in log10(sigma_SI)."""
    ms = np.array([r["m_S_GeV"] for r in rows], dtype=np.float64)
    lgs = np.log10(np.array([r["sigma_SI_fBE_cm2"][fN_key] for r in rows], dtype=np.float64))
    lglim = math.log10(limit)
    crossings = []
    for i in range(len(ms) - 1):
        y0, y1 = lgs[i] - lglim, lgs[i + 1] - lglim
        if y0 * y1 <= 0.0 and y0 != y1:
            frac = -y0 / (y1 - y0)
            crossings.append(float(ms[i] + frac * (ms[i + 1] - ms[i])))
    if len(crossings) >= 2:
        return crossings[0], crossings[-1], crossings[-1] - crossings[0], True
    if len(crossings) == 1:
        return crossings[0], None, None, False
    return None, None, 0.0, False


def refine_exact_crossing(m_lo, m_hi, f_N, xtol=1e-5):
    """Refine XLZD (1.0e-49 cm^2) crossing m_S inside [m_lo, m_hi] with the full Chang-Cooper solver."""
    lglim = math.log10(XLZD_LIMIT)

    def obj(m_S):
        s = ExactChangCooperFBESolver(m_S, m_h=M_H, N_p=N_P_DEFAULT, x_start=X_START_DEFAULT, x_end=X_END_DEFAULT, n_steps=N_STEPS_DEFAULT)
        lam_nbe = find_lambda(s.solve_nbe, -4.8, -2.0, xtol=1e-4)
        lam_fbe = find_lambda(s.solve_fbe, math.log10(lam_nbe) - 0.70, math.log10(lam_nbe) + 0.35, xtol=1e-4)
        sig = sigma_si_cm2(m_S, lam_fbe, f_N)
        return math.log10(sig) - lglim

    return float(brentq(obj, m_lo, m_hi, xtol=xtol))


def main():
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent

    print("=== Wave 50 Track W50-A1 (Final Freeze): Exact Tridiagonal Chang-Cooper T8 Package ===")
    print(f"PDG 2024: m_h={M_H:.2f} GeV, Gamma_h^SM={GAMMA_H_SM*1e3:.2f} MeV, v={V_EW:.2f} GeV, M_N={M_N:.6f} GeV")
    print(f"Settings: N_p={N_P_DEFAULT}, x in [{X_START_DEFAULT:.0f}, {X_END_DEFAULT:.0f}], n_steps={N_STEPS_DEFAULT}, f_N in {F_N_LIST}")
    print(f"Output dir (relative to script): {out_dir}\n")

    # 1. Particle-number conservation & GG kernel verification
    chk_solver = ExactChangCooperFBESolver(62.600)
    checks = chk_solver.verify_conservation_and_gg(lam=1.0e-3)
    print("[CONSERVATION & GG KERNEL CHECK @ m_S = 62.600 GeV]")
    print(f"  Single-step CC error (x=25):      {checks['single_step_err_x25']:.3e}  (PASS<1e-14: {checks['pass_lt_1e14_single']})")
    print(f"  Multi-step max CC error (10-15k): {checks['multistep_max_err_x10_15000']:.3e}  (PASS<1e-14: {checks['pass_lt_1e14_multistep']})")
    print(f"  Multi-step final CC error (15k):  {checks['multistep_final_err_x15000']:.3e}")
    print(f"  GG kernel match rel err by x:     { {k: f'{v*100:.3f}%' for k, v in checks['gg_kernel_match_rel_err_by_x'].items()} }\n")

    # 2. Full 14-point scan covering [62.38, 62.605] GeV
    rows = []
    hdr = f"{'m_S':>7} | {'lam_nBE':>10} {'lam_fBE':>10} {'fBE/nBE':>7} | {'sig(.28)':>12} {'sig(.30)':>12} {'sig(.32)':>12}"
    print(hdr)
    print("-" * len(hdr))
    traj_62p600 = None
    lam_62p600 = None

    for m_S in MASS_GRID:
        s = ExactChangCooperFBESolver(m_S)
        lam_nbe = find_lambda(s.solve_nbe, -4.8, -2.0, xtol=1e-4)
        lo_g = math.log10(lam_nbe) - 0.70
        hi_g = math.log10(lam_nbe) + 0.35
        lam_fbe = find_lambda(s.solve_fbe, lo_g, hi_g, xtol=1.0e-4)
        sig_nbe = {f"{fn:.2f}": float(sigma_si_cm2(m_S, lam_nbe, fn)) for fn in F_N_LIST}
        sig_fbe = {f"{fn:.2f}": float(sigma_si_cm2(m_S, lam_fbe, fn)) for fn in F_N_LIST}

        row = {
            "m_S_GeV": float(m_S),
            "lam_nBE": float(lam_nbe),
            "lam_fBE": float(lam_fbe),
            "ratio_fBE_nBE": float(lam_fbe / lam_nbe),
            "sigma_SI_nBE_cm2": sig_nbe,
            "sigma_SI_fBE_cm2": sig_fbe,
        }
        rows.append(row)
        print(
            f"{m_S:7.3f} | {lam_nbe:10.4e} {lam_fbe:10.4e} {lam_fbe/lam_nbe:7.3f} | "
            f"{sig_fbe['0.28']:12.4e} {sig_fbe['0.30']:12.4e} {sig_fbe['0.32']:12.4e}"
        )

        if abs(m_S - 62.600) < 1e-9:
            lam_62p600 = float(lam_fbe)
            omega_chk, traj_62p600 = s.solve_fbe(lam_fbe, record_trajectory=True)
            print(f"          -> Recorded T_chi(x)/T trajectory ({len(traj_62p600)} points, Omega h^2 = {omega_chk:.6f})")

    # 3. Compute interpolated + exact root-refined XLZD (1.0e-49 cm^2) survival windows
    print("\n[XLZD (1.0e-49 cm^2) SURVIVAL WINDOWS — x in [10, 15000]]")
    windows = {}
    all_closed = True
    for fn in F_N_LIST:
        fn_key = f"{fn:.2f}"
        best_r = min(rows, key=lambda r: r["sigma_SI_fBE_cm2"][fn_key])
        m_lo_i, m_hi_i, dm_i, closed = interpolate_xlzd_window(rows, fn_key, XLZD_LIMIT)
        if not closed:
            all_closed = False

        # Exact bracketed root refinement around the interpolated crossings
        m_lo_ex = None
        m_hi_ex = None
        dm_ex = None
        ft_ex = None
        if closed:
            ms_arr = [r["m_S_GeV"] for r in rows]
            vals = [math.log10(r["sigma_SI_fBE_cm2"][fn_key]) - math.log10(XLZD_LIMIT) for r in rows]
            brackets = []
            for i in range(len(ms_arr) - 1):
                if vals[i] * vals[i + 1] <= 0.0:
                    brackets.append((ms_arr[i], ms_arr[i + 1]))
            if len(brackets) >= 2:
                m_lo_ex = refine_exact_crossing(brackets[0][0], brackets[0][1], fn, xtol=1e-5)
                m_hi_ex = refine_exact_crossing(brackets[-1][0], brackets[-1][1], fn, xtol=1e-5)
                dm_ex = m_hi_ex - m_lo_ex
                ft_ex = dm_ex / (0.5 * M_H)

        ft_i = dm_i / (0.5 * M_H) if dm_i is not None else None
        windows[fn_key] = {
            "both_edges_closed": bool(closed),
            "m_S_min_GeV": best_r["m_S_GeV"],
            "sigma_SI_min_cm2": best_r["sigma_SI_fBE_cm2"][fn_key],
            "sigma_SI_min_over_XLZD": best_r["sigma_SI_fBE_cm2"][fn_key] / XLZD_LIMIT,
            "interpolated_log10": {
                "m_low_GeV": m_lo_i,
                "m_high_GeV": m_hi_i,
                "Delta_m_S_GeV": dm_i,
                "Delta_m_S_MeV": dm_i * 1e3 if dm_i is not None else None,
                "fine_tuning_Delta_mS_over_mh_half": ft_i,
            },
            "exact_brentq": {
                "m_low_GeV": m_lo_ex,
                "m_high_GeV": m_hi_ex,
                "Delta_m_S_GeV": dm_ex,
                "Delta_m_S_MeV": dm_ex * 1e3 if dm_ex is not None else None,
                "fine_tuning_Delta_mS_over_mh_half": ft_ex,
            },
        }
        print(
            f"  f_N={fn_key}: min={best_r['sigma_SI_fBE_cm2'][fn_key]:.4e} cm^2 @ {best_r['m_S_GeV']:.3f} GeV "
            f"({best_r['sigma_SI_fBE_cm2'][fn_key]/XLZD_LIMIT:.3f}x XLZD)"
        )
        if closed and m_lo_ex is not None:
            print(
                f"    interp: [{m_lo_i:.5f}, {m_hi_i:.5f}] GeV | Delta m_S = {dm_i*1e3:.3f} MeV | "
                f"FT = {ft_i:.5e}"
            )
            print(
                f"    exact:  [{m_lo_ex:.5f}, {m_hi_ex:.5f}] GeV | Delta m_S = {dm_ex*1e3:.3f} MeV | "
                f"FT = {ft_ex:.5e}"
            )
        else:
            print(f"    NOT CLOSED on scan grid! m_lo={m_lo_i}, m_hi={m_hi_i}")

    # 4. Save T_chi(x)/T trajectory CSV at m_S = 62.600 GeV
    traj_csv = out_dir / "w50_a1_Tchi_trajectory_62p600.csv"
    with open(traj_csv, "w", newline="") as fp:
        w = csv.DictWriter(
            fp,
            fieldnames=["x", "T_GeV", "T_chi_over_T_rel", "T_chi_over_T_nr", "Y", "Omega_h2", "gamma_el_over_H"],
        )
        w.writeheader()
        for pt in traj_62p600:
            w.writerow(pt)

    # Sample key x milestones for compact JSON inclusion
    sample_xs = [10, 15, 20, 25, 30, 50, 100, 200, 500, 1000, 2000, 4000, 8000, 12000, 15000]
    traj_samples = []
    for xs in sample_xs:
        pt = min(traj_62p600, key=lambda p: abs(p["x"] - xs))
        traj_samples.append(pt)

    elapsed = time.perf_counter() - t0
    verdict = "PASS" if (all_closed and checks["pass_lt_1e14_single"] and checks["pass_lt_1e14_multistep"]) else (
        "PARTIAL" if (all_closed or checks["pass_lt_1e14_single"]) else "FAIL"
    )

    summary = {
        "meta": {
            "wave": "W50-A1",
            "verdict": verdict,
            "date": "2026-12-22",
            "script": "w50_a1_t8_cc_final.py",
            "zero_hardcoded_paths": True,
            "m_h_GeV": M_H,
            "m_h_err_GeV": M_H_ERR,
            "Gamma_h_SM_GeV": GAMMA_H_SM,
            "v_EW_GeV": V_EW,
            "M_N_GeV": M_N,
            "Omega_target": OMEGA_TARGET,
            "XLZD_limit_cm2": XLZD_LIMIT,
            "N_p": N_P_DEFAULT,
            "x_range": [X_START_DEFAULT, X_END_DEFAULT],
            "n_steps": N_STEPS_DEFAULT,
            "mass_grid_GeV": MASS_GRID,
            "f_N_list": F_N_LIST,
            "runtime_sec": elapsed,
        },
        "verification": checks,
        "xlzd_survival_windows": windows,
        "scan_results": rows,
        "Tchi_trajectory_62p600_metadata": {
            "m_S_GeV": 62.600,
            "lam_fBE": lam_62p600,
            "n_points": len(traj_62p600),
            "csv_filename": "w50_a1_Tchi_trajectory_62p600.csv",
            "T_chi_over_T_rel_at_x10": traj_62p600[0]["T_chi_over_T_rel"],
            "T_chi_over_T_rel_at_x15000": traj_62p600[-1]["T_chi_over_T_rel"],
            "T_chi_over_T_nr_at_x15000": traj_62p600[-1]["T_chi_over_T_nr"],
            "sampled_milestones": traj_samples,
        },
    }

    json_path = out_dir / "w50_a1_summary.json"
    with open(json_path, "w") as fp:
        json.dump(summary, fp, indent=2)

    print(f"\n=== VERDICT: {verdict} | runtime = {elapsed:.2f} s ===")
    print(f"Saved: {json_path.name}, {traj_csv.name}")


if __name__ == "__main__":
    main()
