#!/usr/bin/env python3
"""
Wave 13 Agent 3: Bridge 3B Multi-Scale 4D Causal-Set d'Alembertian & Pareto Frontier
======================================================================================
Systematically analyzes three families of 4D causal-set d'Alembertian operators:
  1. Aslanbeigi-Saravani-Sorkin (ASS) minimal-nonlocality M-layer kernels (M = 3..8)
  2. General multi-layer Dowker-Glaser kernels (L = 5, 6, 7 terms; free null-space params)
  3. Two-scale smeared / hybrid kernels with mesoscopic scale l_k = r_s * l_eps

Evaluates exact 10-digit complex poles zeta_4, residues R, Källén-Lehmann sum rule
1 + 2*Re(R) + I_cut = 0, spectral negativity N_neg, IR log-AS FRG dispersion RMS error,
and the full Pareto frontier across:
  (a) IR dispersion matching RMS < 3% on k in [0, k_match]
  (b) Safe LW pole parameter alpha_BD = 2*cos(arg(-zeta_4)) in [0.5, 1.8]
  (c) Scale gap ratio k_LW / k_match (target <= 1.5)
  (d) Continuum-cut ghost negativity N_neg = int_{rho<0} |rho| ds / int |rho| ds
"""

import json
import numpy as np
from scipy.special import kv, jv, yv, gamma, digamma
from scipy.optimize import root, minimize_scalar
from scipy.integrate import quad
import mpmath as mp

C4 = np.pi / 24.0
K_MATCH_LO = 1.286
K_MATCH_MID = 1.493
K_MATCH_HI = 1.700

# Precompute composite Gauss-Legendre quadrature nodes on t in [0, 3.8]
# Since exp(-t^4) < 1e-90 at t = 3.8, this is exact to double precision.
_gl_x, _gl_w = np.polynomial.legendre.leggauss(48)
_edges = np.linspace(0.0, 3.8, 16)
T_NODES = np.concatenate([0.5 * (b - a) * _gl_x + 0.5 * (a + b) for a, b in zip(_edges[:-1], _edges[1:])])
W_NODES = np.concatenate([0.5 * (b - a) * _gl_w for a, b in zip(_edges[:-1], _edges[1:])])
U_NODES = T_NODES**4
EXP_U = np.exp(-U_NODES)

# Fast smaller grid for broad scans (exp(-t^4) < 1e-30 at t=3.1)
_gx2, _gw2 = np.polynomial.legendre.leggauss(40)
_e2 = np.linspace(0.0, 3.2, 6)
T_FAST = np.concatenate([0.5 * (b - a) * _gx2 + 0.5 * (a + b) for a, b in zip(_e2[:-1], _e2[1:])])
W_FAST = np.concatenate([0.5 * (b - a) * _gw2 for a, b in zip(_e2[:-1], _e2[1:])])
U_FAST = T_FAST**4
EXP_FAST = np.exp(-U_FAST)


def moments(C):
    C = np.asarray(C, dtype=float)
    n = np.arange(len(C), dtype=float)
    fac = gamma(n + 1.0)
    def M(p):
        return float(np.sum(C * gamma(n + p) / fac))
    def Mp(p):
        return float(np.sum(C * gamma(n + p) / fac * digamma(n + p)))
    return M, Mp


def g_poly(C, u):
    s = np.zeros_like(u)
    up = np.ones_like(u)
    fac = 1.0
    for n, c in enumerate(C):
        if n > 0:
            up = up * u
            fac *= n
        s = s + c * up / fac
    return s


def solve_ass_coeffs(M):
    """Minimal-nonlocality 4D ASS M-layer kernel: M+1 terms, C_0=1, M(j/2)=0 for j=1..M."""
    ps = [0.5 * (j + 1) for j in range(M)]
    A = np.zeros((M, M))
    b = np.zeros(M)
    for i, p in enumerate(ps):
        b[i] = -gamma(p)
        for n in range(1, M + 1):
            A[i, n - 1] = gamma(n + p) / gamma(n + 1)
    x = np.linalg.solve(A, b)
    return np.array([1.0] + list(x), dtype=float)


def dg_null_basis(L):
    """
    Null space basis for 4D minimal continuum-limit conditions:
      M(1/2) = 0, M(1) = 0, M(3/2) = 0
    for L-term kernel (n = 0..L-1) with C_0 fixed to 0 in perturbations.
    Returns base vector C_BD padded to length L, and matrix V of shape (L-4, L).
    """
    c_bd = np.zeros(L, dtype=float)
    c_bd[:4] = [1.0, -9.0, 16.0, -8.0]
    # Build 3 x (L-1) constraint matrix on n=1..L-1
    ps = [0.5, 1.0, 1.5]
    A = np.zeros((3, L - 1))
    for i, p in enumerate(ps):
        for n in range(1, L):
            A[i, n - 1] = gamma(n + p) / gamma(n + 1)
    # SVD null space
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    null_vecs = Vt[3:, :]  # shape (L-4, L-1)
    # Normalize each basis vector to unit max-abs norm
    V = np.zeros((L - 4, L))
    for k in range(L - 4):
        vec = null_vecs[k]
        V[k, 1:] = vec / np.max(np.abs(vec))
    return c_bd, V


class CausalSetKernel:
    """Single-scale 4D causal-set d'Alembertian propagator G(z) = 1/F(z), z = k^2 l_eps^2."""
    def __init__(self, C, r_s=1.0, name=""):
        self.C = np.asarray(C, dtype=float)
        self.r_s = float(r_s)
        self.name = name
        M, Mp = moments(self.C)
        self.M_res = (M(0.5), M(1.0), M(1.5))
        self.alpha = 3.0 * Mp(1.0)
        k2_raw = np.pi / (64.0 * C4**1.5) * Mp(1.5)
        self.beta = -1.0 / k2_raw if abs(k2_raw) > 1e-30 else np.nan
        self.uv_limit = self.alpha * self.beta / (self.r_s**2)
        self.gw_fast = W_FAST * T_FAST**2 * g_poly(self.C, U_FAST) * EXP_FAST
        self.gw_hi = W_NODES * T_NODES**2 * g_poly(self.C, U_NODES) * EXP_U

    def F(self, z, fast=False):
        """Dimensionless inverse propagator F(z), normalized to F(z) ~ +z as z -> 0."""
        zr = complex(z) * (self.r_s**2)
        kt = np.sqrt(zr) * C4**(-0.25)
        if fast:
            val = np.sum(self.gw_fast * kv(1, kt * T_FAST))
        else:
            val = np.sum(self.gw_hi * kv(1, kt * T_NODES))
        return (-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * val)) / (self.r_s**2)

    def F_prime(self, z):
        """Analytic derivative dF/dz using d/dx(K_1(x)/x) = -K_2(x)/x."""
        zr = complex(z) * (self.r_s**2)
        kt = np.sqrt(zr) * C4**(-0.25)
        val = np.sum(self.gw_hi * T_NODES * kv(2, kt * T_NODES))
        return self.beta * (2.0 * np.pi / (C4 * zr)) * val

    def F_cut(self, s):
        """Exact boundary value F(-s + i0^+) via Bessel J_1, Y_1."""
        sr = float(s) * (self.r_s**2)
        kt = np.sqrt(sr) * C4**(-0.25)
        x = kt * T_NODES
        pref = 2.0 * np.pi**2 / (C4 * kt)
        re_int = np.sum(self.gw_hi * yv(1, x))
        im_int = np.sum(self.gw_hi * jv(1, x))
        reF = -self.beta * (-self.alpha + pref * re_int) / (self.r_s**2)
        imF = -self.beta * (pref * im_int) / (self.r_s**2)
        return reF, imF

    def rho(self, s):
        if s <= 0.0:
            return 0.0
        reF, imF = self.F_cut(s)
        denom = reF * reF + imF * imF
        if denom == 0.0:
            return 0.0
        return (1.0 / np.pi) * imF / denom

    def find_primary_pole(self, z_max=100.0, n_re=30, n_im=20, guess=None):
        """Find the primary complex zero zeta_4 of F(z) in upper-left quadrant (Re<0, Im>0)."""
        if guess is not None:
            sol = root(lambda xy: [self.F(complex(xy[0], xy[1])).real,
                                   self.F(complex(xy[0], xy[1])).imag],
                       [guess.real, guess.imag], tol=1e-13)
            if sol.success and sol.x[0] < 0 and sol.x[1] > 1e-8:
                zr = complex(sol.x[0], sol.x[1])
                if abs(self.F(zr)) < 1e-10:
                    return zr

        # Vectorized coarse scan on unscaled kernel (r_s = 1) then rescale
        s_re = np.linspace(-z_max, -0.5, n_re)
        s_im = np.linspace(0.5, 0.7 * z_max, n_im)
        RE, IM = np.meshgrid(s_re, s_im, indexing="ij")
        Z_grid = (RE + 1j * IM).ravel()
        kt_grid = np.sqrt(Z_grid) * C4**(-0.25)
        # Matrix kv evaluation: (len(Z), len(T_FAST))
        vals = kv(1, kt_grid[:, None] * T_FAST[None, :]) @ self.gw_fast
        F_grid = -self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt_grid)) * vals)
        absF = np.abs(F_grid)
        top_idx = np.argsort(absF)[:6]

        old_rs = self.r_s
        self.r_s = 1.0
        roots = []
        try:
            for idx in top_idx:
                if absF[idx] > 3.0 and len(roots) > 0:
                    break
                g = Z_grid[idx]
                sol = root(lambda xy: [self.F(complex(xy[0], xy[1]), fast=True).real,
                                       self.F(complex(xy[0], xy[1]), fast=True).imag],
                           [g.real, g.imag], tol=1e-12)
                if sol.success:
                    zr = complex(sol.x[0], sol.x[1])
                    if zr.real < -1e-4 and zr.imag > 1e-6 and abs(self.F(zr)) < 1e-9:
                        if all(abs(zr - r) > 1e-3 for r in roots):
                            roots.append(zr)
        finally:
            self.r_s = old_rs

        if not roots:
            return None
        roots.sort(key=lambda r: abs(r))
        return roots[0] / (self.r_s**2)

    def has_real_positive_zero(self, z_max=100.0):
        """Check for unwanted spacelike/tachyonic zero on z > 0."""
        zs = np.logspace(-2, np.log10(z_max), 50)
        kt = np.sqrt(zs) * C4**(-0.25)
        vals = kv(1, kt[:, None] * T_FAST[None, :]) @ self.gw_fast
        F_vals = -self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals)
        return bool(np.any(F_vals.real <= 0.0))

    def k_50(self):
        """Self-referenced momentum k_50% where F(k^2)/k^2 = 0.5."""
        old_rs = self.r_s
        self.r_s = 1.0
        try:
            def h(k):
                z = k * k
                return self.F(z, fast=True).real / z - 0.5
            lo, hi = 0.05, 10.0
            if h(lo) <= 0:
                return np.nan
            while h(hi) > 0 and hi < 100.0:
                hi *= 2.0
            a, b = lo, hi
            for _ in range(40):
                m = 0.5 * (a + b)
                if h(m) > 0:
                    a = m
                else:
                    b = m
            k50_1 = 0.5 * (a + b)
        finally:
            self.r_s = old_rs
        return k50_1 / self.r_s

    def ir_rms_log_as(self, k_match=K_MATCH_MID, c_g=1.0):
        """
        Relative RMS error between F(k^2)/k^2 and 1-parameter log-AS FRG form factor:
          f_FRG(k) = 1 / (1 + c_g * ln(1 + k^2 / Lam^2))
        on k in (0, k_match].
        """
        ks = np.linspace(0.02, k_match, 24)
        zs = ks * ks
        kt = np.sqrt(zs) * C4**(-0.25)
        vals = kv(1, kt[:, None] * T_FAST[None, :]) @ self.gw_fast
        f_cs = (-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals)).real / zs
        def rms_for_loglam(log_lam):
            lam2 = np.exp(2.0 * log_lam)
            f_ref = 1.0 / (1.0 + c_g * np.log1p(zs / lam2))
            return float(np.sqrt(np.mean(((f_cs - f_ref) / f_ref)**2)))
        res = minimize_scalar(rms_for_loglam, bounds=(-2.5, 4.0), method="bounded")
        return float(res.fun), float(np.exp(res.x))

    def ir_rms_pade(self, k_match=K_MATCH_MID):
        """Relative RMS error vs 1-parameter Padé [1/1] form factor 1/(1 + k^2/Lam^2)."""
        ks = np.linspace(0.02, k_match, 24)
        zs = ks * ks
        kt = np.sqrt(zs) * C4**(-0.25)
        vals = kv(1, kt[:, None] * T_FAST[None, :]) @ self.gw_fast
        f_cs = (-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals)).real / zs
        def rms_for_loglam(log_lam):
            lam2 = np.exp(2.0 * log_lam)
            f_ref = 1.0 / (1.0 + zs / lam2)
            return float(np.sqrt(np.mean(((f_cs - f_ref) / f_ref)**2)))
        res = minimize_scalar(rms_for_loglam, bounds=(-2.5, 4.0), method="bounded")
        return float(res.fun), float(np.exp(res.x))

    def spectral_metrics(self, u_max=22.0, n_pts=240, high_acc=False):
        """
        Compute I_cut, N_neg = int_{rho<0} |rho| / int |rho|, min_rho.
        Using variable s = u^2 (ds = 2u du), fully vectorized.
        """
        um = u_max / self.r_s
        if high_acc:
            n_pts = 750
            T_use, gw_use = T_NODES, self.gw_hi
        else:
            T_use, gw_use = T_FAST, self.gw_fast
        us = np.concatenate([
            np.linspace(1e-4 / self.r_s, 3.0 / self.r_s, n_pts // 3, endpoint=False),
            np.linspace(3.0 / self.r_s, 10.0 / self.r_s, n_pts // 2, endpoint=False),
            np.linspace(10.0 / self.r_s, um, n_pts - n_pts // 3 - n_pts // 2),
        ])
        sr = (us * us) * (self.r_s**2)
        kt = np.sqrt(sr) * C4**(-0.25)
        X = kt[:, None] * T_use[None, :]
        re_int = yv(1, X) @ gw_use
        im_int = jv(1, X) @ gw_use
        pref = 2.0 * np.pi**2 / (C4 * kt)
        reF = -self.beta * (-self.alpha + pref * re_int) / (self.r_s**2)
        imF = -self.beta * (pref * im_int) / (self.r_s**2)
        rhos = (1.0 / np.pi) * imF / (reF * reF + imF * imF)
        vals = 2.0 * us * rhos
        tot = float(np.trapezoid(vals, us))
        tot_abs = float(np.trapezoid(np.abs(vals), us))
        tot_neg = float(np.trapezoid(np.maximum(0.0, -vals), us))
        return tot, tot_neg / tot_abs if tot_abs > 0 else np.nan, float(np.min(rhos)), tot_abs


def analyze_ass_family():
    print("=" * 90)
    print("PART 1: ASLANBEIGI-SARAVANI-SORKIN (ASS) MINIMAL-NONLOCALITY M-LAYER KERNELS (M = 3..8)")
    print("=" * 90)
    rows = []
    header = (f"{'M':>2} | {'zeta_4 (Re, Im)':>29} | {'|arg| deg':>9} | {'alpha_BD':>8} | "
              f"{'k_LW':>7} | {'k_50%':>6} | {'kLW/k50':>7} | {'kLW/km':>6} | "
              f"{'RMS_AS%':>7} | {'N_neg':>7} | {'SumRuleErr':>10}")
    print(header)
    print("-" * len(header))

    prev_z = None
    for M in range(3, 9):
        C = solve_ass_coeffs(M)
        kern = CausalSetKernel(C, r_s=1.0, name=f"ASS_M{M}")
        zmax = 80.0 if M <= 5 else 140.0
        guess = prev_z * 1.15 if prev_z is not None else complex(-25.38, 3.80)
        zr = kern.find_primary_pole(z_max=zmax, n_re=60, n_im=40, guess=guess)
        if zr is None:
            zr = kern.find_primary_pole(z_max=zmax, n_re=70, n_im=45, guess=None)
        prev_z = zr
        arg_deg = abs(np.degrees(np.angle(-zr)))
        alpha_bd = 2.0 * np.cos(np.radians(arg_deg))
        k_lw = np.sqrt(abs(zr))
        k50 = kern.k_50()
        R = 1.0 / kern.F_prime(zr)
        rms_as, lam_as = kern.ir_rms_log_as(K_MATCH_MID)
        rms_pd, _ = kern.ir_rms_pade(K_MATCH_MID)
        u_max = max(28.0, 4.5 * k_lw)
        I_cut, n_neg, min_rho, _ = kern.spectral_metrics(u_max=u_max, high_acc=True)
        sr_err = 1.0 + 2.0 * R.real + I_cut
        row = {
            "family": "ASS",
            "M": M,
            "name": f"ASS_M{M}",
            "C": C.tolist(),
            "alpha_norm": kern.alpha,
            "beta_norm": kern.beta,
            "uv_limit": kern.uv_limit,
            "zeta_re": zr.real,
            "zeta_im": zr.imag,
            "arg_deg": arg_deg,
            "alpha_BD": alpha_bd,
            "k_LW": k_lw,
            "k_50": k50,
            "kLW_over_k50": k_lw / k50,
            "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
            "kLW_over_kmatch_hi": k_lw / K_MATCH_HI,
            "R_re": R.real,
            "R_im": R.imag,
            "one_plus_2ReR": 1.0 + 2.0 * R.real,
            "I_cut": I_cut,
            "sum_rule_err": sr_err,
            "N_neg": n_neg,
            "min_rho": min_rho,
            "rms_log_as_pct": 100.0 * rms_as,
            "lam_as": lam_as,
            "rms_pade_pct": 100.0 * rms_pd,
        }
        rows.append(row)
        print(f"{M:>2} | {zr.real:+13.8f} {zr.imag:+13.8f}j | {arg_deg:9.5f} | {alpha_bd:8.5f} | "
              f"{k_lw:7.4f} | {k50:6.4f} | {k_lw/k50:7.4f} | {k_lw/K_MATCH_MID:6.3f} | "
              f"{100*rms_as:6.3f}% | {n_neg:7.4f} | {sr_err:+.2e}")
    return rows


def verify_bd_mpmath():
    """Verify M=3 (4D BD) pole and residue to 12+ digits with mpmath."""
    mp.mp.dps = 22
    c4 = mp.pi / 24
    alpha = mp.mpf(1)
    beta = 4 / mp.sqrt(6)
    gx, gw = np.polynomial.legendre.leggauss(80)
    ts = [mp.mpf(float(0.5 * 3.8 * (x + 1.0))) for x in gx]
    ws = [mp.mpf(float(0.5 * 3.8 * w)) for w in gw]
    def g_mp(u):
        return 1 - 9 * u + 8 * u**2 - mp.mpf(8) / 6 * u**3
    gws = [w * t**2 * g_mp(t**4) * mp.exp(-t**4) for t, w in zip(ts, ws)]

    def F_mp(z):
        kt = mp.sqrt(z) * c4**(-mp.mpf('0.25'))
        val = sum(gw_i * mp.besselk(1, kt * t) for gw_i, t in zip(gws, ts))
        return -beta * (-alpha + (4 * mp.pi / (c4 * kt)) * val)

    def Fp_mp(z):
        kt = mp.sqrt(z) * c4**(-mp.mpf('0.25'))
        val = sum(gw_i * t * mp.besselk(2, kt * t) for gw_i, t in zip(gws, ts))
        return beta * (2 * mp.pi / (c4 * z)) * val

    z0 = mp.mpc(-25.38404131, 3.79522482)
    zr = mp.findroot(F_mp, z0, tol=1e-16)
    R = 1 / Fp_mp(zr)
    arg_deg = abs(mp.arg(-zr) * 180 / mp.pi)
    alpha_bd = 2 * mp.cos(mp.arg(-zr))
    print("\n" + "=" * 90)
    print("MPMATH HIGH-PRECISION CHECK: 4D BENINCASA-DOWKER (M=3)")
    print("=" * 90)
    print(f"zeta_4          = {mp.nstr(zr.real, 14)} + {mp.nstr(zr.imag, 14)}j")
    print(f"|zeta_4|        = {mp.nstr(abs(zr), 14)}, k_LW = sqrt|zeta_4| = {mp.nstr(mp.sqrt(abs(zr)), 14)}")
    print(f"|arg(-zeta_4)|  = {mp.nstr(arg_deg, 12)} deg")
    print(f"alpha_BD        = {mp.nstr(alpha_bd, 14)}")
    print(f"R_BD            = {mp.nstr(R.real, 14)} + {mp.nstr(R.imag, 14)}j")
    print(f"1 + 2*Re(R_BD)  = {mp.nstr(1 + 2*R.real, 14)}")
    print(f"|F(zeta_4)|     = {mp.nstr(abs(F_mp(zr)), 6)}")
    return {
        "zeta_re": float(zr.real), "zeta_im": float(zr.imag),
        "k_LW": float(mp.sqrt(abs(zr))), "arg_deg": float(arg_deg),
        "alpha_BD": float(alpha_bd), "R_re": float(R.real), "R_im": float(R.imag),
        "one_plus_2ReR": float(1 + 2 * R.real),
    }


def scan_dowker_glaser():
    """
    Scan general multi-layer Dowker-Glaser kernels with free null-space coefficients
    beyond the minimal 4D box + R conditions (M(1/2)=M(1)=M(3/2)=0).
    """
    print("\n" + "=" * 90)
    print("PART 2: GENERAL MULTI-LAYER DOWKER-GLASER NULL-SPACE SCAN (L = 5, 6, 7 TERMS)")
    print("=" * 90)
    rng = np.random.default_rng(20261221)
    samples = []

    # L=5 (1 free parameter lambda_1): exact 1D sweep
    c_bd5, V5 = dg_null_basis(5)
    lam_grid = np.concatenate([
        np.linspace(-6.0, -0.5, 12),
        np.linspace(-0.4, 2.0, 20),
        np.linspace(2.5, 20.0, 18),
    ])
    print(f"Scanning L=5 (1D free coeff, {len(lam_grid)} points)...")
    for lam in lam_grid:
        C = c_bd5 + lam * V5[0]
        kern = CausalSetKernel(C, r_s=1.0, name=f"DG5_{lam:.2f}")
        if not np.isfinite(kern.beta) or kern.beta <= 0 or kern.alpha <= 0:
            continue
        if kern.has_real_positive_zero(z_max=60.0):
            continue
        zr = kern.find_primary_pole(z_max=100.0, n_re=35, n_im=24)
        if zr is None:
            continue
        arg_deg = abs(np.degrees(np.angle(-zr)))
        alpha_bd = 2.0 * np.cos(np.radians(arg_deg))
        k_lw = np.sqrt(abs(zr))
        k50 = kern.k_50()
        if not np.isfinite(k50) or k50 <= 0:
            continue
        rms_as, _ = kern.ir_rms_log_as(K_MATCH_MID)
        _, n_neg, min_rho, _ = kern.spectral_metrics(u_max=max(24.0, 4.0 * k_lw), n_pts=300, high_acc=False)
        samples.append({
            "family": "DG_L5", "name": kern.name, "C": C.tolist(),
            "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg_deg, "alpha_BD": alpha_bd,
            "k_LW": k_lw, "k_50": k50, "kLW_over_k50": k_lw / k50,
            "kLW_over_kmatch_mid": k_lw / K_MATCH_MID, "N_neg": n_neg, "min_rho": min_rho,
            "rms_log_as_pct": 100.0 * rms_as,
        })

    # L=6 (2 free parameters) and L=7 (3 free parameters): Latin / random scan + ASS seeds
    for L, n_samp, scale in [(6, 120, 12.0), (7, 120, 15.0)]:
        c_bd, V = dg_null_basis(L)
        print(f"Scanning L={L} ({L-4}D free null-space, {n_samp} samples)...")
        for i in range(n_samp):
            # Mix log-uniform scales to sample both near-BD and strongly deformed kernels
            mag = 10.0 ** rng.uniform(-0.7, np.log10(scale))
            direction = rng.normal(size=L - 4)
            direction /= np.linalg.norm(direction)
            lam = mag * direction
            C = c_bd + lam @ V
            kern = CausalSetKernel(C, r_s=1.0, name=f"DG{L}_{i}")
            if not np.isfinite(kern.beta) or kern.beta <= 0 or kern.alpha <= 0:
                continue
            if kern.has_real_positive_zero(z_max=60.0):
                continue
            zr = kern.find_primary_pole(z_max=100.0, n_re=32, n_im=22)
            if zr is None:
                continue
            arg_deg = abs(np.degrees(np.angle(-zr)))
            alpha_bd = 2.0 * np.cos(np.radians(arg_deg))
            k_lw = np.sqrt(abs(zr))
            k50 = kern.k_50()
            if not np.isfinite(k50) or k50 <= 0:
                continue
            rms_as, _ = kern.ir_rms_log_as(K_MATCH_MID)
            _, n_neg, min_rho, _ = kern.spectral_metrics(u_max=max(24.0, 4.0 * k_lw), n_pts=280, high_acc=False)
            samples.append({
                "family": f"DG_L{L}", "name": kern.name, "C": C.tolist(),
                "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg_deg, "alpha_BD": alpha_bd,
                "k_LW": k_lw, "k_50": k50, "kLW_over_k50": k_lw / k50,
                "kLW_over_kmatch_mid": k_lw / K_MATCH_MID, "N_neg": n_neg, "min_rho": min_rho,
                "rms_log_as_pct": 100.0 * rms_as,
            })

    print(f"Total valid DG kernels found (no real tachyonic pole, alpha>0, beta>0): {len(samples)}")
    safe = [s for s in samples if 0.5 <= s["alpha_BD"] <= 1.8]
    print(f"  Of which in safe LW window alpha_BD in [0.5, 1.8]: {len(safe)}")
    if samples:
        min_klw = min(samples, key=lambda x: x["k_LW"])
        min_nneg = min(samples, key=lambda x: x["N_neg"])
        min_ratio = min(samples, key=lambda x: x["kLW_over_k50"])
        print(f"  Lowest k_LW (all DG):      {min_klw['name']} k_LW={min_klw['k_LW']:.4f}, alpha={min_klw['alpha_BD']:.4f}, N_neg={min_klw['N_neg']:.4f}, kLW/k50={min_klw['kLW_over_k50']:.4f}")
        print(f"  Lowest N_neg (all DG):     {min_nneg['name']} N_neg={min_nneg['N_neg']:.4f}, k_LW={min_nneg['k_LW']:.4f}, alpha={min_nneg['alpha_BD']:.4f}, kLW/k50={min_nneg['kLW_over_k50']:.4f}")
        print(f"  Lowest kLW/k50 (all DG):   {min_ratio['name']} kLW/k50={min_ratio['kLW_over_k50']:.4f}, k_LW={min_ratio['k_LW']:.4f}, alpha={min_ratio['alpha_BD']:.4f}, N_neg={min_ratio['N_neg']:.4f}")
    if safe:
        s_min_klw = min(safe, key=lambda x: x["k_LW"])
        s_min_nneg = min(safe, key=lambda x: x["N_neg"])
        print(f"  Lowest k_LW (safe alpha):  {s_min_klw['name']} k_LW={s_min_klw['k_LW']:.4f}, alpha={s_min_klw['alpha_BD']:.4f}, N_neg={s_min_klw['N_neg']:.4f}, kLW/k50={s_min_klw['kLW_over_k50']:.4f}")
        print(f"  Lowest N_neg (safe alpha): {s_min_nneg['name']} N_neg={s_min_nneg['N_neg']:.4f}, k_LW={s_min_nneg['k_LW']:.4f}, alpha={s_min_nneg['alpha_BD']:.4f}, kLW/k50={s_min_nneg['kLW_over_k50']:.4f}")
    return samples


def scan_two_scale_smeared(ass_rows):
    """
    Part 3: Two-scale smeared kernels l_k = r_s * l_eps AND genuine two-scale
    hybrid superpositions F_hyb(z) = (1 - w) F_1(z) + w * r_s^{-2} F_2(r_s^2 z).
    """
    print("\n" + "=" * 90)
    print("PART 3A: PURE SMEARED SCALE-SHIFTED ASS KERNELS (l_k = r_s * l_eps)")
    print("=" * 90)
    print(f"{'Kernel':>12} | {'r_s':>5} | {'k_LW':>6} | {'kLW/km':>6} | {'alpha_BD':>8} | {'RMS_AS%':>7} | {'RMS_Pd%':>7} | {'N_neg':>7}")
    print("-" * 78)
    smeared_rows = []
    for M in [3, 6, 8]:
        row = next(r for r in ass_rows if r["M"] == M)
        C = row["C"]
        for r_s in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
            kern = CausalSetKernel(C, r_s=r_s, name=f"ASS_M{M}_rs{r_s:.1f}")
            k_lw = row["k_LW"] / r_s
            rms_as, _ = kern.ir_rms_log_as(K_MATCH_MID)
            rms_pd, _ = kern.ir_rms_pade(K_MATCH_MID)
            srow = {
                "family": f"Smeared_M{M}", "name": kern.name, "r_s": r_s,
                "k_LW": k_lw, "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
                "kLW_over_kmatch_hi": k_lw / K_MATCH_HI,
                "alpha_BD": row["alpha_BD"], "kLW_over_k50": row["kLW_over_k50"],
                "rms_log_as_pct": 100.0 * rms_as, "rms_pade_pct": 100.0 * rms_pd,
                "N_neg": row["N_neg"],
            }
            smeared_rows.append(srow)
            if r_s in [1.0, 2.0, 3.0, 3.5, 4.0]:
                print(f"{kern.name:>12} | {r_s:5.1f} | {k_lw:6.3f} | {k_lw/K_MATCH_MID:6.3f} | "
                      f"{row['alpha_BD']:8.5f} | {100*rms_as:6.3f}% | {100*rms_pd:6.3f}% | {row['N_neg']:7.4f}")

    # Part 3B: Genuine Two-Scale Hybrid Superposition (1-w)*F_M3(z) + w*r_s^-2*F_M6(r_s^2*z)
    print("\n" + "=" * 90)
    print("PART 3B: TWO-SCALE HYBRID SUPERPOSITION (1-w)*ASS_M3(l_eps) + w*ASS_M6(r_s*l_eps)")
    print("=" * 90)
    k_m3 = CausalSetKernel(solve_ass_coeffs(3), r_s=1.0, name="M3")
    k_m6 = CausalSetKernel(solve_ass_coeffs(6), r_s=1.0, name="M6")
    hyb_rows = []
    for w in [0.2, 0.5, 0.8]:
        for r_s in [1.5, 2.5, 3.5, 4.5]:
            k_m6s = CausalSetKernel(solve_ass_coeffs(6), r_s=r_s, name=f"M6_rs{r_s}")
            def F_hyb(z, w=w, k2=k_m6s, fast=False):
                return (1.0 - w) * k_m3.F(z, fast=fast) + w * k2.F(z, fast=fast)
            def rho_hyb(s, w=w, k2=k_m6s):
                r1, i1 = k_m3.F_cut(s)
                r2, i2 = k2.F_cut(s)
                reF = (1.0 - w) * r1 + w * r2
                imF = (1.0 - w) * i1 + w * i2
                return (1.0 / np.pi) * imF / (reF**2 + imF**2)
            # Find primary pole (smallest |zeta|)
            best = (1e9, None)
            zmax = 40.0
            for re in np.linspace(-zmax, -0.5, 40):
                for im in np.linspace(0.3, 25.0, 26):
                    v = abs(F_hyb(complex(re, im), fast=True))
                    if v < best[0]:
                        best = (v, complex(re, im))
            sol = root(lambda xy: [F_hyb(complex(xy[0], xy[1])).real, F_hyb(complex(xy[0], xy[1])).imag],
                       [best[1].real, best[1].imag], tol=1e-12)
            if not sol.success or sol.x[0] >= 0 or abs(F_hyb(complex(sol.x[0], sol.x[1]))) > 1e-8:
                continue
            zr = complex(sol.x[0], sol.x[1])
            arg_deg = abs(np.degrees(np.angle(-zr)))
            alpha_bd = 2.0 * np.cos(np.radians(arg_deg))
            k_lw = np.sqrt(abs(zr))
            # IR RMS
            ks = np.linspace(0.02, K_MATCH_MID, 32)
            f_cs = np.array([F_hyb(k * k, fast=True).real / (k * k) for k in ks])
            res = minimize_scalar(
                lambda ll: float(np.sqrt(np.mean(((f_cs - 1.0 / (1.0 + np.log1p(ks**2 / np.exp(2*ll)))) /
                                                  (1.0 / (1.0 + np.log1p(ks**2 / np.exp(2*ll)))))**2))),
                bounds=(-2.5, 4.0), method="bounded"
            )
            rms_as = float(res.fun)
            # Spectral negativity
            us = np.concatenate([
                np.linspace(1e-4, 3.0, 120, endpoint=False),
                np.linspace(3.0, 10.0, 150, endpoint=False),
                np.linspace(10.0, 28.0, 120),
            ])
            vals = np.array([2.0 * u * rho_hyb(u * u) for u in us])
            tot_abs = float(np.trapezoid(np.abs(vals), us))
            tot_neg = float(np.trapezoid(np.maximum(0.0, -vals), us))
            n_neg = tot_neg / tot_abs if tot_abs > 0 else np.nan
            hrow = {
                "family": "Hybrid_M3_M6", "name": f"Hyb_w{w:.1f}_rs{r_s:.1f}",
                "w": w, "r_s": r_s,
                "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg_deg,
                "alpha_BD": alpha_bd, "k_LW": k_lw,
                "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
                "rms_log_as_pct": 100.0 * rms_as, "N_neg": n_neg,
            }
            hyb_rows.append(hrow)
            print(f"{hrow['name']:>14} | k_LW={k_lw:6.3f} | kLW/km={k_lw/K_MATCH_MID:5.3f} | "
                  f"|arg|={arg_deg:6.2f} deg | alpha={alpha_bd:7.4f} | RMS_AS={100*rms_as:5.2f}% | N_neg={n_neg:6.4f}")
    return smeared_rows, hyb_rows


def compute_pareto(all_points):
    """
    Identify Pareto-optimal points minimizing:
      (k_LW / k_match_mid, alpha_BD_penalty_or_value, N_neg, rms_log_as_pct)
    Here we restrict to rms < 3% and compute 3D Pareto frontier over
    (k_LW/k_match_mid, alpha_BD, N_neg).
    """
    eligible = [p for p in all_points if p["rms_log_as_pct"] < 3.0 and np.isfinite(p["N_neg"])]
    pareto = []
    for i, p in enumerate(eligible):
        dominated = False
        for j, q in enumerate(eligible):
            if i == j:
                continue
            if (q["kLW_over_kmatch_mid"] <= p["kLW_over_kmatch_mid"] and
                q["alpha_BD"] <= p["alpha_BD"] and
                q["N_neg"] <= p["N_neg"] and
                (q["kLW_over_kmatch_mid"] < p["kLW_over_kmatch_mid"] or
                 q["alpha_BD"] < p["alpha_BD"] or
                 q["N_neg"] < p["N_neg"])):
                dominated = True
                break
        if not dominated:
            pareto.append(p)
    pareto.sort(key=lambda x: x["kLW_over_kmatch_mid"])
    return pareto


def main():
    ass_rows = analyze_ass_family()
    bd_mp = verify_bd_mpmath()
    dg_rows = scan_dowker_glaser()
    smeared_rows, hyb_rows = scan_two_scale_smeared(ass_rows)

    all_pts = ass_rows + dg_rows + smeared_rows + hyb_rows
    # Check joint satisfaction of ALL four criteria (a)-(d):
    # (a) rms < 3%, (b) 0.5 <= alpha_BD <= 1.8, (c) k_LW / k_match <= 1.5, (d) N_neg == 0 (or < 0.05)
    abc_mid = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and 0.5 <= p["alpha_BD"] <= 1.8 and p["kLW_over_kmatch_mid"] <= 1.5]
    abc_hi = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and 0.5 <= p["alpha_BD"] <= 1.8 and (p["k_LW"] / K_MATCH_HI) <= 1.5]
    low_nneg = [p for p in all_pts if p["N_neg"] < 0.15]

    print("\n" + "=" * 90)
    print("PART 4: JOINT SATISFACTION & PARETO FRONTIER VERDICT")
    print("=" * 90)
    print(f"Total kernels evaluated across all 3 families: {len(all_pts)}")
    print(f"  Satisfy (a) RMS<3% + (b) alpha in [0.5,1.8] + (c) kLW/kmatch<=1.5 (kmatch=1.493): {len(abc_mid)}")
    print(f"  Satisfy (a) RMS<3% + (b) alpha in [0.5,1.8] + (c) kLW/kmatch<=1.5 (kmatch=1.700): {len(abc_hi)}")
    print(f"  Satisfy N_neg < 0.15 (any alpha/scale):                                           {len(low_nneg)}")
    print(f"  Global minimum N_neg observed: {min(p['N_neg'] for p in all_pts):.5f}")

    pareto = compute_pareto(all_pts)
    print(f"\nPareto frontier (RMS < 3%, minimizing kLW/k_match, alpha_BD, N_neg): {len(pareto)} points")
    print(f"{'Name':>16} | {'Family':>12} | {'kLW/km':>6} | {'alpha_BD':>8} | {'N_neg':>7} | {'RMS_AS%':>7}")
    print("-" * 72)
    for p in pareto[:20]:
        print(f"{p['name']:>16} | {p['family']:>12} | {p['kLW_over_kmatch_mid']:6.3f} | {p['alpha_BD']:8.5f} | {p['N_neg']:7.4f} | {p['rms_log_as_pct']:6.3f}%")

    out = {
        "bd_mpmath": bd_mp,
        "ass_rows": ass_rows,
        "dg_summary_count": len(dg_rows),
        "dg_best_safe": sorted([d for d in dg_rows if 0.5 <= d["alpha_BD"] <= 1.8], key=lambda x: x["k_LW"])[:10],
        "dg_best_nneg": sorted(dg_rows, key=lambda x: x["N_neg"])[:10],
        "smeared_rows": smeared_rows,
        "hybrid_rows": hyb_rows,
        "pareto_top20": pareto[:20],
        "abc_mid_count": len(abc_mid),
        "abc_hi_count": len(abc_hi),
        "min_nneg_global": float(min(p["N_neg"] for p in all_pts)),
    }
    with open("/working_dir/c_35ac9c9163e4eae3/wave13_bridge3b_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved full results to wave13_bridge3b_results.json")


if __name__ == "__main__":
    main()
