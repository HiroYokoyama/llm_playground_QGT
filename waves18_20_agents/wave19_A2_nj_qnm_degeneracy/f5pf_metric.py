"""Exact Newman-Janis rotating F5^PF metric and horizon-existence solver.

Static metric function:
    f_5^PF(r) = 1 - 2 M r^4 / D(r)
where
    D(r) = r^5 + (12 M l^2 - 10 l^3) r^2 + (15 l^4 - 16 M l^3) r + (6 M l^4 - 6 l^5)

Effective mass:
    m_5^PF(r) = (r / 2) * (1 - f_5^PF(r)) = M r^5 / D(r)

Newman-Janis rotating metric function:
    Delta(r) = r^2 - 2 m_5^PF(r) r + a^2
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def D_poly(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """Denominator polynomial D(r) of f_5^PF(r)."""
    c2 = 12.0 * M * ell**2 - 10.0 * ell**3
    c1 = 15.0 * ell**4 - 16.0 * M * ell**3
    c0 = 6.0 * M * ell**4 - 6.0 * ell**5
    return r**5 + c2 * r**2 + c1 * r + c0


def dD_dr(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """First derivative D'(r)."""
    c2 = 12.0 * M * ell**2 - 10.0 * ell**3
    c1 = 15.0 * ell**4 - 16.0 * M * ell**3
    return 5.0 * r**4 + 2.0 * c2 * r + c1


def d2D_dr2(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """Second derivative D''(r)."""
    c2 = 12.0 * M * ell**2 - 10.0 * ell**3
    return 20.0 * r**3 + 2.0 * c2


def m_eff(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """Effective mass function m_5^PF(r) = M r^5 / D(r)."""
    if ell == 0.0:
        return np.full_like(r, M, dtype=float) if isinstance(r, np.ndarray) else float(M)
    return M * r**5 / D_poly(r, M, ell)


def dm_dr(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """First derivative m'(r)."""
    if ell == 0.0:
        return np.zeros_like(r, dtype=float) if isinstance(r, np.ndarray) else 0.0
    D = D_poly(r, M, ell)
    Dp = dD_dr(r, M, ell)
    return M * (5.0 * r**4 * D - r**5 * Dp) / (D * D)


def f_static(r: float | np.ndarray, M: float, ell: float) -> float | np.ndarray:
    """Static metric function f_5^PF(r) = 1 - 2 m(r) / r."""
    return 1.0 - 2.0 * m_eff(r, M, ell) / r


def Delta(r: float | np.ndarray, M: float, a: float, ell: float) -> float | np.ndarray:
    """Newman-Janis rotating horizon function Delta(r) = r^2 - 2 m(r) r + a^2."""
    return r**2 - 2.0 * m_eff(r, M, ell) * r + a**2


def dDelta_dr(r: float | np.ndarray, M: float, a: float, ell: float) -> float | np.ndarray:
    """First derivative Delta'(r)."""
    return 2.0 * r - 2.0 * (m_eff(r, M, ell) + r * dm_dr(r, M, ell))


def find_min_Delta(M: float, a: float, ell: float) -> tuple[float, float]:
    """Find the minimum of Delta(r) for r > max(ell, 1e-6 * M)."""
    r_lo = max(1.0001 * ell, 0.05 * M) if ell > 0 else 0.01 * M
    r_hi = 2.5 * M
    # Coarse grid to bracket minimum cleanly
    grid = np.linspace(r_lo, r_hi, 400)
    vals = Delta(grid, M, a, ell)
    idx = int(np.argmin(vals))
    b_lo = grid[max(0, idx - 2)]
    b_hi = grid[min(len(grid) - 1, idx + 2)]
    res = minimize_scalar(
        lambda r: float(Delta(r, M, a, ell)),
        bounds=(b_lo, b_hi),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return float(res.x), float(res.fun)


def find_l_max(a_over_M: float, M: float = 1.0) -> tuple[float, float]:
    """Find exact horizon-existence limit l_max(a)/M and extremal horizon r_ext/M."""
    a = a_over_M * M
    if a_over_M == 0.0:
        # Static limit M_crit = 5/4 l => l_max/M = 0.8
        ell_hi = 0.85 * M
    else:
        ell_hi = 0.79 * M

    def min_val(ell: float) -> float:
        _, dmin = find_min_Delta(M, a, ell)
        return dmin

    # Bracket root where min(Delta) crosses 0
    lo = 1e-6 * M
    # Check if lo < 0
    if min_val(lo) >= 0:
        return 0.0, float("nan")

    # Find upper bound where min_val > 0
    hi = min(0.05 * M if a_over_M > 0.95 else 0.8 * M, ell_hi)
    while min_val(hi) < 0 and hi < 0.85 * M:
        hi = min(hi * 1.5, 0.85 * M)

    ell_max = brentq(min_val, lo, hi, xtol=1e-13, rtol=1e-13)
    r_ext, _ = find_min_Delta(M, a, ell_max)
    return ell_max / M, r_ext / M


def find_horizons(M: float, a: float, ell: float) -> tuple[float, float]:
    """Return (r_minus, r_plus) for Delta(r) = 0."""
    if ell == 0.0:
        disc = max(0.0, M**2 - a**2)
        return M - np.sqrt(disc), M + np.sqrt(disc)
    r_min, d_min = find_min_Delta(M, a, ell)
    if d_min > 0:
        raise ValueError(f"No horizon exists for a={a}, ell={ell}: min(Delta)={d_min:.3e}")
    r_hi = 2.5 * M
    r_plus = brentq(lambda r: float(Delta(r, M, a, ell)), r_min, r_hi, xtol=1e-14, rtol=1e-14)
    r_lo = max(1.00001 * ell, 1e-6 * M)
    if Delta(r_lo, M, a, ell) * d_min < 0:
        r_minus = brentq(lambda r: float(Delta(r, M, a, ell)), r_lo, r_min, xtol=1e-14, rtol=1e-14)
    else:
        r_minus = r_min
    return float(r_minus), float(r_plus)


def surface_gravity(M: float, a: float, ell: float, r_plus: float | None = None) -> float:
    """Horizon surface gravity kappa_+ = Delta'(r_+) / [2 (r_+^2 + a^2)]."""
    if r_plus is None:
        _, r_plus = find_horizons(M, a, ell)
    return float(dDelta_dr(r_plus, M, a, ell) / (2.0 * (r_plus**2 + a**2)))


def horizon_omega(a: float, r_plus: float) -> float:
    """Horizon angular velocity Omega_H = a / (r_+^2 + a^2)."""
    return float(a / (r_plus**2 + a**2))


def echo_time_delay(M: float, a: float, ell: float, r_plus: float | None = None) -> tuple[float, float, float]:
    """Compute OWA-like cavity echo delay time Delta t_echo = 2 |r*(r_peak) - r*(r_min_wall)|.

    For a near-extremal/horizonless or Planck-core reflected cavity, uses the
    tortoise coordinate integral dr*/dr = (r^2 + a^2) / Delta(r) from
    r_plus + eps (where eps ~ l_P or curvature/Planck scale r_+ - r_ext)
    out to the light-ring / potential peak r_peak.
    Returns (r_plus, r_peak, dt_echo_ln_approx) and exact integral to r_plus + 1e-2*ell.
    """
    from scipy.integrate import quad

    if r_plus is None:
        _, r_plus = find_horizons(M, a, ell)
    r_min, _ = find_horizons(M, a, ell)
    # Approximate light-ring peak for prograde l=m=2 modes (Kerr value)
    a_star = a / M
    r_ph = 2.0 * M * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-a_star)))
    # Cavity width between r_plus + delta_r (where delta_r ~ 0.01*ell) and r_ph
    kappa = surface_gravity(M, a, ell, r_plus)
    # Integrate dr*/dr from r_plus + dx to r_ph
    dx = max(1e-6 * M, (r_plus - r_min) * 1e-2)
    r_inner = r_plus + dx
    val, _ = quad(lambda r: (r**2 + a**2) / float(Delta(r, M, a, ell)), r_inner, r_ph, limit=200)
    # Also return analytic 2 / kappa * ln(r_ph / dx) leading term
    return float(kappa), float(r_ph), float(2.0 * val)


if __name__ == "__main__":
    spins = [0.0, 0.50, 0.70, 0.90, 0.99]
    print("=== Exact Rotating Newman-Janis F5^PF Horizon-Existence Limit ===")
    print(f"{'a/M':>6} | {'l_max/M':>12} | {'r_ext/M':>10} | {'r_Kerr+/M':>10} | {'kappa_98*M':>12} | {'kappa_Kerr*M':>12} | {'dr_+/r_+ (%)':>12}")
    print("-" * 92)
    for a_star in spins:
        l_max, r_ext = find_l_max(a_star, M=1.0)
        ell_98 = 0.98 * l_max
        r_m, r_p = find_horizons(1.0, a_star, ell_98)
        r_mk, r_pk = find_horizons(1.0, a_star, 0.0)
        kap_98 = surface_gravity(1.0, a_star, ell_98, r_p)
        kap_k = surface_gravity(1.0, a_star, 0.0, r_pk)
        dr_pct = 100.0 * (r_p - r_pk) / r_pk
        print(f"{a_star:6.2f} | {l_max:12.6f} | {r_ext:10.6f} | {r_pk:10.6f} | {kap_98:12.6f} | {kap_k:12.6f} | {dr_pct:12.4f}")

    # Verify static M_crit = 5/4 l
    print("\nStatic check at M=1.25, l=1.0:")
    print(f"  f(1.0) = {f_static(1.0, 1.25, 1.0):.3e}")
    print(f"  Delta(1.0) = {Delta(1.0, 1.25, 0.0, 1.0):.3e}")
    print(f"  Delta'(1.0) = {dDelta_dr(1.0, 1.25, 0.0, 1.0):.3e}")
    print(f"  l_max/M (static) = {find_l_max(0.0, 1.0)[0]:.6f} (exact 4/5 = 0.800000)")
