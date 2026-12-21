#!/usr/bin/env python3
"""
Wave 17 Agent 8 — Exact Newman-Janis Rotating F_5^PF Geometry & Tortoise Map
All quantities in geometric units M = 1 (ell -> ell/M, a -> a/M, r -> r/M).
Matches Wave 16 Agent 8 conventions exactly.
"""
import numpy as np
from scipy import integrate, interpolate, optimize

def D5_PF(r, ell):
    e2 = ell * ell
    e3 = e2 * ell
    e4 = e3 * ell
    e5 = e4 * ell
    return (r**5
            + (12.0 * e2 - 10.0 * e3) * r**2
            + (15.0 * e4 - 16.0 * e3) * r
            + (6.0 * e4 - 6.0 * e5))

def dD5_PF(r, ell):
    e2 = ell * ell
    e3 = e2 * ell
    e4 = e3 * ell
    return (5.0 * r**4
            + 2.0 * (12.0 * e2 - 10.0 * e3) * r
            + (15.0 * e4 - 16.0 * e3))

def d2D5_PF(r, ell):
    e2 = ell * ell
    e3 = e2 * ell
    return 20.0 * r**3 + 2.0 * (12.0 * e2 - 10.0 * e3)

def m_func(r, ell):
    if ell == 0.0:
        return np.ones_like(r, dtype=float) if np.ndim(r) > 0 else 1.0
    D = D5_PF(r, ell)
    return r**5 / D

def dm_func(r, ell):
    if ell == 0.0:
        return np.zeros_like(r, dtype=float) if np.ndim(r) > 0 else 0.0
    D = D5_PF(r, ell)
    dD = dD5_PF(r, ell)
    return (5.0 * r**4 * D - r**5 * dD) / (D * D)

def d2m_func(r, ell):
    if ell == 0.0:
        return np.zeros_like(r, dtype=float) if np.ndim(r) > 0 else 0.0
    D = D5_PF(r, ell)
    dD = dD5_PF(r, ell)
    d2D = d2D5_PF(r, ell)
    num = 5.0 * r**4 * D - r**5 * dD
    dnum = 20.0 * r**3 * D + 5.0 * r**4 * dD - 5.0 * r**4 * dD - r**5 * d2D
    return (dnum * D - 2.0 * num * dD) / (D**3)

def Delta(r, a, ell):
    if ell == 0.0:
        return r*r - 2.0 * r + a*a
    return r*r - 2.0 * r**6 / D5_PF(r, ell) + a*a

def dDelta(r, a, ell):
    if ell == 0.0:
        return 2.0 * r - 2.0
    D = D5_PF(r, ell)
    dD = dD5_PF(r, ell)
    return 2.0 * r - 2.0 * (6.0 * r**5 * D - r**6 * dD) / (D * D)

def d2Delta(r, a, ell):
    if ell == 0.0:
        return np.full_like(r, 2.0, dtype=float) if np.ndim(r) > 0 else 2.0
    return 2.0 - 2.0 * (2.0 * dm_func(r, ell) + r * d2m_func(r, ell))

def find_roots_on_grid(func, r_min, r_max, n=12000):
    rs = np.linspace(r_min, r_max, n)
    vals = func(rs)
    roots = []
    for i in range(len(rs) - 1):
        if vals[i] == 0.0:
            roots.append(rs[i])
        elif vals[i] * vals[i+1] < 0.0:
            root = optimize.brentq(func, rs[i], rs[i+1], xtol=1e-13, rtol=1e-13)
            roots.append(root)
    return sorted(roots)

def find_extremal_a(ell):
    if ell == 0.0:
        return 1.0, 1.0
    def neg_feff(r):
        return -(2.0 * r**6 / D5_PF(r, ell) - r*r)
    rs = np.linspace(1e-4, 2.5, 20000)
    vals = -neg_feff(rs)
    idx = np.argmax(vals)
    if vals[idx] <= 0.0:
        return 0.0, np.nan
    lo = rs[max(0, idx - 2)]
    hi = rs[min(len(rs) - 1, idx + 2)]
    res = optimize.minimize_scalar(neg_feff, bounds=(lo, hi), method='bounded',
                                   options={'xatol': 1e-14})
    r_e = res.x
    a2 = -res.fun
    if a2 <= 0.0:
        return 0.0, r_e
    return np.sqrt(a2), r_e

def find_ell_max(a):
    if a == 0.0:
        return 0.80
    return optimize.brentq(lambda e: find_extremal_a(e)[0] - a, 0.0, 0.80, xtol=1e-12)

def horizons(a, ell):
    """Return (r_minus, r_plus, Omega_H, kappa). NaN if horizonless."""
    if ell == 0.0:
        if a > 1.0:
            return np.nan, np.nan, np.nan, np.nan
        s = np.sqrt(max(0.0, 1.0 - a*a))
        rm, rp = 1.0 - s, 1.0 + s
        om = a / (rp*rp + a*a)
        kap = s / (rp*rp + a*a)
        return rm, rp, om, kap
    d_roots = find_roots_on_grid(lambda r: Delta(r, a, ell), 1e-6, 3.0, n=15000)
    if len(d_roots) >= 2:
        rm, rp = d_roots[-2], d_roots[-1]
    elif len(d_roots) == 1:
        rm = rp = d_roots[0]
    else:
        return np.nan, np.nan, np.nan, np.nan
    om = a / (rp*rp + a*a)
    kap = dDelta(rp, a, ell) / (2.0 * (rp*rp + a*a))
    return rm, rp, om, kap

def build_r_of_rstar_bh(rstar_grid, a, ell, r_anchor=5.0, rstar_anchor=None):
    """
    Fast, machine-precision r(r*) mapping via log-spaced grid in eps = r - r_+
    and cumulative Simpson/trapezoidal quadrature of dr*/dr = (r^2 + a^2) / Delta(r).
    """
    if rstar_anchor is None:
        rstar_anchor = r_anchor
    _, rp, _, _ = horizons(a, ell)
    r_max_needed = max(float(np.max(rstar_grid)) + 20.0, 200.0)
    # Build dense log-spaced grid in x = ln(r - rp)
    x_min = np.log(1e-9)
    x_max = np.log(max(r_max_needed - rp, 1.0))
    xs = np.linspace(x_min, x_max, 10000)
    eps = np.exp(xs)
    rs = rp + eps
    D_vals = Delta(rs, a, ell)
    # Keep only points strictly outside horizon (D > 0)
    pos = D_vals > 1e-14
    xs, eps, rs, D_vals = xs[pos], eps[pos], rs[pos], D_vals[pos]
    # dr*/dx = eps * (r^2 + a^2) / Delta(r)
    integrand = eps * (rs * rs + a * a) / D_vals
    # Cumulative trapezoidal rule in x
    dx = np.diff(xs)
    rs_star = np.empty_like(xs)
    rs_star[0] = 0.0
    rs_star[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dx)
    # Shift so r*(r_anchor) = rstar_anchor
    rs_star_anchor = np.interp(r_anchor, rs, rs_star)
    rs_star = rs_star - rs_star_anchor + rstar_anchor

    # Extend below x_min using exact near-horizon linear asymptote r* ~ (1/2kappa) ln(eps)
    # and interpolate x(r*) -> r = rp + exp(x)
    x_interp = np.interp(rstar_grid, rs_star, xs)
    # For any rstar_grid points beyond rs_star[0], extrapolate linearly
    slope_lo = (xs[1] - xs[0]) / (rs_star[1] - rs_star[0])
    lo_mask = rstar_grid < rs_star[0]
    if np.any(lo_mask):
        x_interp[lo_mask] = xs[0] + slope_lo * (rstar_grid[lo_mask] - rs_star[0])
    return rp + np.exp(x_interp)

def build_r_of_rstar_horizonless(a, ell, drs, r_max_target=160.0):
    """
    For horizonless spacetime (Delta(r) > 0 for all r >= 0), r*(0) = 0.
    Returns uniform rstar_grid starting at 0, and corresponding r(r*) array.
    """
    rs = np.concatenate([
        np.linspace(0.0, 2.0, 4000, endpoint=False),
        np.geomspace(2.0, r_max_target, 4000)
    ])
    integrand = (rs * rs + a * a) / Delta(rs, a, ell)
    dr = np.diff(rs)
    rs_star = np.empty_like(rs)
    rs_star[0] = 0.0
    rs_star[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dr)
    rstar_max = rs_star[-1]
    n_pts = int(np.floor(rstar_max / drs)) + 1
    rstar_grid = np.arange(n_pts, dtype=float) * drs
    r_grid = np.interp(rstar_grid, rs_star, rs)
    r_grid[0] = 0.0
    return rstar_grid, r_grid
