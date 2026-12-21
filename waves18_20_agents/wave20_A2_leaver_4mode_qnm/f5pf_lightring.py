"""Exploratory exact Newman-Janis equatorial light-ring solver for regular BH
candidates (Hayward, Bardeen, Fan-Wang / F5-type m(r) = M r^5 / (r^5 + ell^5))
to compare Q_F5(a=0.99, ell/ell_max) against W19-A2 reference Q_F5 = 68.58
and check WKB breakdown at a>=0.70, ell/ell_max=0.98.

Units: G = c = 1, M = 1.
"""
import json
import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar


def mass_fn(r, ell, family):
    if ell == 0.0:
        return 1.0, 0.0, 0.0
    if family == "hayward":
        # m(r) = M r^3 / (r^3 + 2 M ell^2)
        c = 2.0 * ell * ell
        d = r**3 + c
        m = r**3 / d
        dm = 3.0 * c * r**2 / (d**2)
        d2m = 6.0 * c * r * (c - 2.0 * r**3) / (d**3)
        return m, dm, d2m
    elif family == "bardeen":
        # m(r) = M r^3 / (r^2 + ell^2)^(3/2)
        e2 = ell * ell
        u = r * r + e2
        m = r**3 / (u**1.5)
        dm = 3.0 * e2 * r**2 / (u**2.5)
        d2m = 3.0 * e2 * r * (2.0 * e2 - 3.0 * r**2) / (u**3.5)
        return m, dm, d2m
    elif family == "f5_pade":
        # F5-like higher-order regular core: m(r) = M r^5 / (r^5 + 2 M ell^4)
        c = 2.0 * (ell**4)
        d = r**5 + c
        m = r**5 / d
        dm = 5.0 * c * r**4 / (d**2)
        d2m = 5.0 * c * r**3 * (4.0 * c - 6.0 * r**5) / (d**3)
        return m, dm, d2m
    elif family == "kn_equiv":
        # Reissner-Nordstrom / Kerr-Newman comparison: 2 r m(r) = 2 r - ell^2
        # i.e. m(r) = 1 - ell^2 / (2 r)
        m = 1.0 - 0.5 * ell * ell / r
        dm = 0.5 * ell * ell / (r * r)
        d2m = -ell * ell / (r**3)
        return m, dm, d2m
    else:
        raise ValueError(f"Unknown family: {family}")


def Delta_and_derivs(r, a, ell, family):
    m, dm, d2m = mass_fn(r, ell, family)
    D = r * r - 2.0 * r * m + a * a
    dD = 2.0 * r - 2.0 * m - 2.0 * r * dm
    d2D = 2.0 - 4.0 * dm - 2.0 * r * d2m
    return D, dD, d2D


def find_horizon_and_ell_max(a, family):
    """Find extremal ell_max(a) where min_{r>0} Delta(r, a, ell) = 0."""
    def min_Delta(ell):
        res = minimize_scalar(
            lambda r: Delta_and_derivs(r, a, ell, family)[0],
            bounds=(0.05, 2.5),
            method="bounded",
        )
        return res.fun

    # Upper bracket where min_Delta > 0
    hi = 0.1
    while min_Delta(hi) <= 0.0 and hi < 5.0:
        hi *= 1.5
    if min_Delta(hi) <= 0.0:
        return None
    return brentq(min_Delta, 0.0, hi, xtol=1e-12)


def find_outer_horizon(a, ell, family):
    """Find outer horizon r_+ (largest root of Delta(r) = 0)."""
    res = minimize_scalar(
        lambda r: Delta_and_derivs(r, a, ell, family)[0],
        bounds=(0.05, 2.5),
        method="bounded",
    )
    r_min = res.x
    if res.fun > 0:
        return None
    return brentq(lambda r: Delta_and_derivs(r, a, ell, family)[0], r_min, 3.0, xtol=1e-13)


def find_light_ring(a, ell, family, prograde=True):
    """Exact equatorial circular null geodesic (r_ph, b, Omega_ph, lambda_ph)."""
    r_plus = find_outer_horizon(a, ell, family)
    if r_plus is None:
        return None

    # Condition from R(r)=0 and R'(r)=0:
    # Let u = b - a. Then R = (r^2 - a*u)^2 - Delta * u^2 = 0
    # => r^2 - a*u = sgn * sqrt(Delta) * u  =>  u = r^2 / (a + sgn * sqrt(Delta))
    # For prograde (b > a, u > 0), sgn = +1; for retrograde (b < 0, u < 0), sgn = -1.
    sgn = 1.0 if prograde else -1.0

    def dR_dr_cond(r):
        D, dD, _ = Delta_and_derivs(r, a, ell, family)
        if D <= 0:
            return float("nan")
        sqD = math.sqrt(D)
        denom = a + sgn * sqD
        # Multiply original equation 4*r*sgn*sqD - dD * r^2 / denom = 0 by denom:
        # 4 * r * sgn * sqD * (a + sgn * sqD) - dD * r^2 = 0
        # i.e. 4 * (a * sgn * sqD + D) - r * dD = 0  (completely pole-free!)
        return 4.0 * (a * sgn * sqD + D) - r * dD

    # Bracket r_ph outside r_plus
    grid = np.linspace(r_plus + 1e-5, 5.5, 600)
    vals = np.array([dR_dr_cond(r) for r in grid])
    r_ph = None
    for i in range(len(grid) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] <= 0:
            r_ph = brentq(dR_dr_cond, grid[i], grid[i + 1], xtol=1e-13)
            break
    if r_ph is None:
        return None

    D, dD, d2D = Delta_and_derivs(r_ph, a, ell, family)
    sqD = math.sqrt(D)
    u = r_ph * r_ph / (a + sgn * sqD)
    b = u + a
    Omega_ph = 1.0 / b  # coordinate angular velocity dphi/dt of null geodesic

    # Exact R''(r_ph) / E^2:
    # R(r) = (r^2 - a*u)^2 - D(r)*u^2  (at fixed b => fixed u)
    # R'(r) = 4 r (r^2 - a*u) - dD * u^2
    # R''(r) = 4 (r^2 - a*u) + 8 r^2 - d2D * u^2
    R2 = 4.0 * (r_ph * r_ph - a * u) + 8.0 * r_ph * r_ph - d2D * u * u

    # Exact (r^2 * dt/dlambda) / E at equatorial plane:
    # r^2 dt/dlambda / E = [ (r^2+a^2)(r^2+a^2 - a*b) / D + a*(b - a) ]
    #                    = [ (r^2+a^2)(r^2 - a*u) / D + a*u ]
    # Using r^2 - a*u = sgn * sqD * u:
    #   = (r^2 + a^2) * sgn * u / sqD + a*u
    tdot_r2 = (r_ph * r_ph + a * a) * (r_ph * r_ph - a * u) / D + a * u

    if R2 <= 0 or tdot_r2 <= 0:
        return {"r_plus": r_plus, "r_ph": r_ph, "Omega_ph": Omega_ph, "lambda_ph": float("nan"), "R2": R2}
    lambda_ph = math.sqrt(R2 / 2.0) / abs(tdot_r2)

    return {
        "r_plus": r_plus,
        "r_ph": r_ph,
        "b": b,
        "Omega_ph": Omega_ph,
        "lambda_ph": lambda_ph,
        "R2": R2,
        "delta_r_ph": r_ph - r_plus,
    }


def main():
    with open("kerr_qnm_exact.json") as f:
        kerr = json.load(f)

    print("Testing candidate NJ regular-BH families vs W19-A2 reference:")
    print("  Kerr (2,2,0) a=0.99: Q_Kerr =", f"{kerr['220']['0.99']['Q']:.4f}")
    print("  W19-A2 F5^PF a=0.99: Q_F5 = 68.58 (ratio Q_F5/Q_Kerr =", f"{68.58 / kerr['220']['0.99']['Q']:.4f})")
    print()

    for family in ["hayward", "bardeen", "f5_pade", "kn_equiv"]:
        print(f"=== Family: {family} ===")
        print(f"{'a':>5} {'ell_max':>9} {'ell/emax':>8} {'r_+':>7} {'r_ph+':>7} {'Om_F5/Om_K':>11} {'lam_F5/lam_K':>13} {'Q_est(220)':>11}")
        for a in [0.0, 0.50, 0.70, 0.90, 0.95, 0.99]:
            emax = find_horizon_and_ell_max(a, family)
            lr_k = find_light_ring(a, 0.0, family, prograde=True)
            Q_k_exact = kerr["220"][f"{a}"]["Q"]
            for frac in [0.50, 0.90, 0.98]:
                ell = frac * emax
                lr = find_light_ring(a, ell, family, prograde=True)
                om_r = lr["Omega_ph"] / lr_k["Omega_ph"]
                lam_r = lr["lambda_ph"] / lr_k["lambda_ph"]
                Q_est = Q_k_exact * (om_r / lam_r)
                print(
                    f"{a:5.2f} {emax:9.5f} {frac:8.2f} {lr['r_plus']:7.4f} {lr['r_ph']:7.4f} "
                    f"{om_r:11.6f} {lam_r:13.6f} {Q_est:11.4f}"
                )
        print()


if __name__ == "__main__":
    main()
