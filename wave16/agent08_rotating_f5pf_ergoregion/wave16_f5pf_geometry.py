#!/usr/bin/env python3
"""
Wave 16 Agent 8 — Script 1: Exact Newman-Janis Rotating F_5^PF Metric Geometry
Computes:
  - D_5^PF(r) positivity verification
  - Exact extremal curve a_max(ell/M) via Delta(r_e)=0, Delta'(r_e)=0
  - Horizon radii r_+, r_-, Omega_H, surface gravity kappa, r_ergo(pi/2)
  - Horizonless ergoregion boundaries for representative (ell/M, a/M) > a_max
All quantities in units of M = 1 (so ell -> ell/M, a -> a/M, r -> r/M).
"""
import numpy as np
from scipy import optimize

# ---------- Metric functions (M = 1 units) ----------

def D5_PF(r, ell):
    """Denominator D_5^PF(r) for M = 1."""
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
    D = D5_PF(r, ell)
    return r**5 / D

def dm_func(r, ell):
    D = D5_PF(r, ell)
    dD = dD5_PF(r, ell)
    return (5.0 * r**4 * D - r**5 * dD) / (D * D)

def f5_PF(r, ell):
    """Static metric function f_5^PF(r) = 1 - 2 m(r)/r."""
    return 1.0 - 2.0 * r**4 / D5_PF(r, ell)

def Delta(r, a, ell):
    """Boyer-Lindquist Delta(r) = r^2 - 2 m(r) r + a^2."""
    return r*r - 2.0 * r**6 / D5_PF(r, ell) + a*a

def dDelta(r, a, ell):
    D = D5_PF(r, ell)
    dD = dD5_PF(r, ell)
    return 2.0 * r - 2.0 * (6.0 * r**5 * D - r**6 * dD) / (D * D)

def find_roots_on_grid(func, r_min, r_max, n=10000):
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
    """
    Find exact extremal spin a_max(ell) where min_{r>0} Delta(r, a_max, ell) = 0.
    Uses f_eff(r) = 2 m(r) r - r^2; a_max^2 = max_{r>0} f_eff(r).
    """
    if ell == 0.0:
        return 1.0, 1.0
    def neg_feff(r):
        return -(2.0 * r**6 / D5_PF(r, ell) - r*r)
    # Grid search first to bracket global max for r > 0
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

def horizons_and_ergo(a, ell):
    """Return (r_minus, r_plus, Omega_H, kappa, r_ergo_minus, r_ergo_plus)."""
    d_roots = find_roots_on_grid(lambda r: Delta(r, a, ell), 1e-6, 3.0, n=15000)
    e_roots = find_roots_on_grid(lambda r: f5_PF(r, ell), 1e-6, 3.0, n=15000)
    if len(d_roots) >= 2:
        r_minus, r_plus = d_roots[-2], d_roots[-1]
        Om_H = a / (r_plus**2 + a**2)
        kappa = dDelta(r_plus, a, ell) / (2.0 * (r_plus**2 + a**2))
    elif len(d_roots) == 1:
        r_minus = r_plus = d_roots[0]
        Om_H = a / (r_plus**2 + a**2)
        kappa = dDelta(r_plus, a, ell) / (2.0 * (r_plus**2 + a**2))
    else:
        r_minus = r_plus = np.nan
        Om_H = np.nan
        kappa = np.nan
    if len(e_roots) >= 2:
        re_minus, re_plus = e_roots[-2], e_roots[-1]
    elif len(e_roots) == 1:
        re_minus = re_plus = e_roots[0]
    else:
        re_minus = re_plus = np.nan
    return r_minus, r_plus, Om_H, kappa, re_minus, re_plus


def main():
    print("=" * 78)
    print("1. POSITIVITY CHECK OF D_5^PF(r) AT M_crit = 5/4 ell (i.e. ell/M = 0.8)")
    print("=" * 78)
    ell_crit = 0.8
    # Scale by ell^5
    rs_u = np.linspace(0.0, 5.0, 100000)
    # In units of ell: r = u * ell, M = 1.25 ell => D / ell^5 = u^5 + 5 u^2 - 5 u + 1.5
    d_norm = D5_PF(rs_u * ell_crit, ell_crit) / (ell_crit**5)
    idx_min = np.argmin(d_norm)
    res_min = optimize.minimize_scalar(
        lambda u: D5_PF(u * ell_crit, ell_crit) / (ell_crit**5),
        bounds=(max(0.0, rs_u[idx_min]-0.1), rs_u[idx_min]+0.1),
        method='bounded', options={'xatol': 1e-14}
    )
    print(f"At M = M_crit = 5/4 ell: min D_5^PF/ell^5 = {res_min.fun:.8f} at r/ell = {res_min.x:.8f}")
    print(f"  Check f_5^PF(r_e) at M_crit: r_e/ell = 1.0 gives f_5^PF = {f5_PF(1.0*ell_crit, ell_crit):.3e}")

    print("\n" + "=" * 78)
    print("2. EXACT EXTREMAL HORIZON CURVE a_max(ell/M)")
    print("=" * 78)
    ell_list = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25,
                0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80]
    print(f"{'ell/M':>8} | {'a_max/M':>10} | {'r_e/M':>10} | {'Omega_H*M':>10} | {'r_ergo,+/M':>10}")
    print("-" * 62)
    for ell in ell_list:
        am, re = find_extremal_a(ell)
        om = am / (re**2 + am**2) if not np.isnan(re) and am > 0 else 0.0
        _, _, _, _, _, rep = horizons_and_ergo(am, ell)
        print(f"{ell:8.4f} | {am:10.6f} | {re:10.6f} | {om:10.6f} | {rep:10.6f}")

    # Invert a_max(ell) for target a/M values
    print("\n" + "=" * 78)
    print("3. CRITICAL ell_max/M FOR TARGET SPINS a/M")
    print("=" * 78)
    target_as = [0.50, 0.70, 0.80, 0.90, 0.95, 0.99]
    print(f"{'a/M':>8} | {'ell_max/M':>12} | {'r_e/M':>10} | {'Omega_H*M':>10} | {'r_ergo,+/M':>10}")
    print("-" * 64)
    for ta in target_as:
        ell_max = optimize.brentq(lambda e: find_extremal_a(e)[0] - ta, 0.0, 0.80, xtol=1e-12)
        _, re = find_extremal_a(ell_max)
        om = ta / (re**2 + ta**2)
        _, _, _, _, _, rep = horizons_and_ergo(ta, ell_max)
        print(f"{ta:8.2f} | {ell_max:12.8f} | {re:10.6f} | {om:10.6f} | {rep:10.6f}")

    # Horizon table across a/M in [0.0, 0.99] for Kerr and F_5^PF
    print("\n" + "=" * 78)
    print("4. HORIZON & ERGOSPHERE TABLE ACROSS a/M IN [0.0, 0.99]")
    print("   Comparing Kerr (ell/M=0) vs F_5^PF (ell/M=0.030, valid up to a/M=0.99)")
    print("=" * 78)
    a_vals = [0.0, 0.20, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99]
    ell_cmp = 0.030
    print(f"{'a/M':>5} | {'r_+^K':>8} {'r_-^K':>8} {'Om_H^K':>8} | {'r_+^PF':>8} {'r_-^PF':>8} {'Om_H^PF':>8} {'r_ergo^+':>8}")
    print("-" * 82)
    for a in a_vals:
        rmK, rpK, omK, kK, _, reK = horizons_and_ergo(a, 0.0)
        rmP, rpP, omP, kP, _, reP = horizons_and_ergo(a, ell_cmp)
        print(f"{a:5.2f} | {rpK:8.5f} {rmK:8.5f} {omK:8.5f} | {rpP:8.5f} {rmP:8.5f} {omP:8.5f} {reP:8.5f}")

    # Also print near-extremal F_5^PF table at a/M = 0.70, 0.90, 0.99
    print("\n" + "=" * 78)
    print("5. NEAR-EXTREMAL F_5^PF GEOMETRY (ell/M just below ell_max)")
    print("=" * 78)
    for a in [0.70, 0.90, 0.99]:
        ell_max = optimize.brentq(lambda e: find_extremal_a(e)[0] - a, 0.0, 0.80, xtol=1e-12)
        for frac in [0.5, 0.9, 0.98, 0.999]:
            ell = frac * ell_max
            rm, rp, om, kap, rem, rep = horizons_and_ergo(a, ell)
            print(f"a={a:.2f}, ell={ell:.6f} ({frac*100:5.1f}% ell_max): "
                  f"r_-={rm:.5f}, r_+={rp:.5f}, Om_H={om:.5f}, kappa={kap:.5f}, r_ergo+={rep:.5f}")

    # Horizonless ergoregion check
    print("\n" + "=" * 78)
    print("6. HORIZONLESS ULTRA-COMPACT ERGOREGION CASES (a > a_max)")
    print("=" * 78)
    cases = [
        (0.99, 0.05),
        (0.99, 0.10),
        (0.99, 0.20),
        (0.90, 0.35),
        (0.90, 0.40),
        (0.90, 0.50),
        (0.90, 0.75),
    ]
    print(f"{'a/M':>5} {'ell/M':>6} {'a_max':>8} | {'min Delta':>10} {'r_minD':>8} | {'r_ergo,-':>9} {'r_ergo,+':>9} {'width':>8}")
    print("-" * 80)
    for a, ell in cases:
        am, _ = find_extremal_a(ell)
        res = optimize.minimize_scalar(lambda r: Delta(r, a, ell), bounds=(1e-4, 2.5), method='bounded')
        e_roots = find_roots_on_grid(lambda r: f5_PF(r, ell), 1e-6, 3.0, n=15000)
        if len(e_roots) >= 2:
            rem, rep = e_roots[-2], e_roots[-1]
            w = rep - rem
        else:
            rem = rep = w = np.nan
        print(f"{a:5.2f} {ell:6.3f} {am:8.5f} | {res.fun:10.6f} {res.x:8.5f} | {rem:9.5f} {rep:9.5f} {w:8.5f}")

if __name__ == "__main__":
    main()
