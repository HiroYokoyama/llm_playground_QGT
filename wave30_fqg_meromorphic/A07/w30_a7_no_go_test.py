#!/usr/bin/env python3
"""
Wave 30 Track A7: No-Go Test for 4D Lorentz-Invariant Causal-Set Kernels.

Tests whether any finite-layer K-layer 4D Benincasa-Dowker kernel
    K(xi) = exp(-xi) * sum_{n=0}^{K-1} (C_n / n!) * xi^n   (K = 4, 5, 6, 7, 8)
or smooth stretched-exponential smearing profile
    f(tau/ell) = exp(-(tau/ell)^p)                         (p = 2, 4, 6, 8)
can cancel the logarithmic branch cuts c_{m,log} and achieve an entire /
meromorphic symbol F_K(z) with Im F_K(-s + i0^+) = 0 for all s > 0.
"""

import json
import csv
import math
import numpy as np
import mpmath as mp
from scipy import special, integrate

mp.mp.dps = 60

# ---------------------------------------------------------------------------
# 1. Exact Mellin moments for K(xi) = exp(-xi) * sum_{n=0}^{K-1} (C_n/n!) xi^n
# ---------------------------------------------------------------------------
def mellin_K(r, C):
    """M[K](r) = int_0^inf xi^{r-1} K(xi) dxi = Gamma(r) * P_{K-1}(r)."""
    r = mp.mpf(r)
    return sum(C[n] / mp.factorial(n) * mp.gamma(n + r) for n in range(len(C)))

def mellin_K_prime(r, C):
    """d/dr M[K](r) = int_0^inf xi^{r-1} ln(xi) K(xi) dxi."""
    r = mp.mpf(r)
    return sum(C[n] / mp.factorial(n) * mp.gamma(n + r) * mp.digamma(n + r) for n in range(len(C)))

def P_poly(r, C):
    """Rising-factorial polynomial P_{K-1}(r) = M[K](r) / Gamma(r)."""
    r = mp.mpf(r)
    val = mp.mpf(0)
    poch = mp.mpf(1)
    for n in range(len(C)):
        if n > 0:
            poch *= (r + n - 1)
        val += C[n] / mp.factorial(n) * poch
    return val

# ---------------------------------------------------------------------------
# 2. Exact small-z coefficients for F_K(z) with xi = c * tau^p
#    F_K(z) = alpha * (-1 + (4*pi/sqrt(z)) * int_0^inf dtau tau^2 K_1(sqrt(z)*tau) K(c*tau^p))
# ---------------------------------------------------------------------------
def log_coeff_zm(m, C, alpha, c, p):
    """Exact coefficient of z^m ln(z) in F_K(z)."""
    m = int(m)
    p = mp.mpf(p)
    r = mp.mpf(2 * m + 4) / p
    pref = mp.mpf(2) * mp.pi / (p * mp.mpf(2)**(2 * m + 1) * c**r * mp.factorial(m) * mp.factorial(m + 1))
    return alpha * pref * mellin_K(r, C)

def const_coeff_c0(C, alpha, c, p):
    """Exact z^0 term assuming c_{0,log} = 0 (M[K](4/p) = 0)."""
    p = mp.mpf(p)
    r = mp.mpf(4) / p
    # From (1/p) * M'[K](r) times (4*pi / (2*p*c^r))
    I0 = (mp.mpf(2) * mp.pi / (p**2 * c**r)) * mellin_K_prime(r, C)
    return alpha * (-1 + I0)

def linear_coeff_c1(C, alpha, c, p):
    """Exact z^1 term assuming c_{1,log} = 0 (M[K](6/p) = 0)."""
    p = mp.mpf(p)
    r = mp.mpf(6) / p
    # m = 1: 4*pi / (2^3 * 1! * 2!) = pi/4; divided by p*c^r and times (1/p)*M'[K](r)
    I1 = (mp.pi / (mp.mpf(4) * p**2 * c**r)) * mellin_K_prime(r, C)
    return alpha * I1

# ---------------------------------------------------------------------------
# 3. Solve linear system for K-layer kernel coefficients C_0..C_{K-1} and alpha
# ---------------------------------------------------------------------------
def solve_K_layer(K, p=4, c=None):
    """
    Solve for C_0..C_{K-1} and alpha such that:
      - c_{-1} = 0        (M[K](2/p) = 0)
      - c_{0,log} = 0     (M[K](4/p) = 0)
      - c_{1,log} = 0     (M[K](6/p) = 0)
      - c_{m,log} = 0     for m = 2, ..., K-3   (M[K]((2m+4)/p) = 0)
      - c_0 = 0           (constant term vanishes: I0 = 1)
      - c_1 = -1          (GR limit fixes alpha)
    Note: Total linear equations for C_n = (K - 1) homogeneous + 1 inhomogeneous = K.
    """
    p = mp.mpf(p)
    if c is None:
        c = mp.pi / 24 if p == 4 else mp.mpf(1)

    A = mp.matrix(K, K)
    b = mp.matrix(K, 1)

    # Row 0..K-2: M[K](2j/p) = 0 for j = 1, 2, ..., K-1
    # Divide out Gamma(2j/p) -> P_{K-1}(2j/p) = 0 for cleaner conditioning
    for j in range(1, K):
        r = mp.mpf(2 * j) / p
        poch = mp.mpf(1)
        for n in range(K):
            if n > 0:
                poch *= (r + n - 1)
            A[j - 1, n] = poch / mp.factorial(n)
        b[j - 1] = mp.mpf(0)

    # Row K-1: c_0 = 0 => (2*pi / (p^2 * c^{4/p})) * M'[K](4/p) = 1
    r0 = mp.mpf(4) / p
    scale0 = mp.mpf(2) * mp.pi / (p**2 * c**r0)
    for n in range(K):
        A[K - 1, n] = scale0 * mp.gamma(n + r0) * mp.digamma(n + r0) / mp.factorial(n)
    b[K - 1] = mp.mpf(1)

    C_vec = mp.lu_solve(A, b)
    C = [C_vec[n] for n in range(K)]

    # Fix alpha so that c_1 = -1
    I1 = linear_coeff_c1(C, mp.mpf(1), c, p)
    alpha = mp.mpf(-1) / I1
    return C, alpha, c

# ---------------------------------------------------------------------------
# 4. Exact Timelike Discontinuity Im F_K(-s + i0^+) via Hankel Transform
#    For z = -s + i0^+, sqrt(z) = i*sqrt(s),
#    K_1(i*x) = -(pi/2)*(J_1(x) - i*Y_1(x))
#    => (1/(i*sqrt(s))) * K_1(i*sqrt(s)*tau) = (pi/(2*sqrt(s))) * (Y_1 + i*J_1)
#    => Im F_K(-s + i0^+) = alpha * (2*pi^2 / sqrt(s)) * int_0^inf dtau tau^2 J_1(sqrt(s)*tau) K(c*tau^p)
# ---------------------------------------------------------------------------
def im_F_direct_mp(s, C, alpha, c, p, eps=mp.mpf('1e-25')):
    """Direct complex-plane evaluation of Im F_K(-s + i*eps)."""
    z = mp.mpc(-s, eps)
    sz = mp.sqrt(z)
    def integrand(tau):
        xi = c * tau**p
        poly = sum(C[n] / mp.factorial(n) * xi**n for n in range(len(C)))
        return tau**2 * mp.besselk(1, sz * tau) * poly * mp.exp(-xi)
    val = alpha * (-1 + (4 * mp.pi / sz) * mp.quad(integrand, [0, mp.inf]))
    return mp.im(val)

def im_F_hankel_scipy(s_arr, C_flt, alpha_flt, c_flt, p_flt):
    """
    Fast high-accuracy numerical evaluation of Im F_K(-s + i0^+) for an array of s > 0.
    For p=4, uses Gauss-Laguerre quadrature in xi = c*tau^4, or adaptive quad on tau.
    Wait: since J_1(sqrt(s)*tau) oscillates at large s, we integrate in tau up to
    the exponential cutoff tau_max = (45/c)^(1/p) with adaptive split panels or
    dense Gauss-Legendre quadrature so every oscillation is resolved.
    """
    out = np.zeros_like(s_arr, dtype=np.float64)
    K = len(C_flt)
    facts = np.array([math.factorial(n) for n in range(K)], dtype=np.float64)
    coeff = C_flt / facts
    tau_max = (50.0 / c_flt) ** (1.0 / p_flt)

    # Precompute base nodes for low/moderate s; for high s subdivide by Bessel zeros
    for idx, s in enumerate(s_arr):
        ks = math.sqrt(s)
        n_osc = ks * tau_max / math.pi
        if n_osc <= 120:
            n_pts = max(400, int(16 * max(n_osc, 25)))
            # Use composite Gauss-Legendre on [0, tau_max]
            n_panels = max(4, int(np.ceil(n_pts / 64)))
            edges = np.linspace(0.0, tau_max, n_panels + 1)
            gl_x, gl_w = np.polynomial.legendre.leggauss(64)
            total = 0.0
            for j in range(n_panels):
                a, b = edges[j], edges[j + 1]
                t = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
                w = 0.5 * (b - a) * gl_w
                xi = c_flt * (t ** p_flt)
                # Evaluate polynomial via Horner
                poly = np.zeros_like(xi)
                for n in range(K - 1, -1, -1):
                    poly = poly * xi + coeff[n]
                K_val = np.exp(-xi) * poly
                total += np.sum(w * (t ** 2) * special.j1(ks * t) * K_val)
            out[idx] = alpha_flt * (2.0 * math.pi**2 / ks) * total
        else:
            # Asymptotic regime: use scipy.integrate.quad with limit
            def f_int(t):
                xi = c_flt * (t ** p_flt)
                poly = 0.0
                for n in range(K - 1, -1, -1):
                    poly = poly * xi + coeff[n]
                return t * t * special.j1(ks * t) * math.exp(-xi) * poly
            val, _ = integrate.quad(f_int, 0.0, tau_max, limit=400, epsabs=1e-13, epsrel=1e-10)
            out[idx] = alpha_flt * (2.0 * math.pi**2 / ks) * val
    return out

def im_F_hankel_exact_mp(s, C, alpha, c, p):
    """Exact arbitrary-precision Hankel transform evaluation of Im F_K(-s + i0^+)."""
    s = mp.mpf(s)
    ks = mp.sqrt(s)
    tau_max = (mp.mpf(80) / c) ** (mp.mpf(1) / p)
    def integrand(tau):
        xi = c * tau**p
        poly = sum(C[n] / mp.factorial(n) * xi**n for n in range(len(C)))
        return tau**2 * mp.besselj(1, ks * tau) * poly * mp.exp(-xi)
    # Split smoothly for high accuracy
    n_osc = float(ks * tau_max / mp.pi)
    if n_osc < 10:
        val = mp.quad(integrand, [0, tau_max])
    else:
        n_split = int(math.ceil(n_osc / 2))
        pts = [tau_max * i / n_split for i in range(n_split + 1)]
        val = mp.quad(integrand, pts)
    return alpha * (2 * mp.pi**2 / ks) * val

def spectral_stats(s_grid, im_vals):
    """Compute sign changes, peak positive/negative values, and negative-norm weight fractions."""
    # Linear s measure: int |Im F| ds
    abs_im = np.abs(im_vals)
    neg_im = np.maximum(0.0, -im_vals)
    pos_im = np.maximum(0.0, im_vals)

    # Trapezoidal integration on linear s
    tot_lin = float(np.trapezoid(abs_im, s_grid))
    neg_lin = float(np.trapezoid(neg_im, s_grid))
    pos_lin = float(np.trapezoid(pos_im, s_grid))
    w_neg_lin = neg_lin / tot_lin if tot_lin > 0 else 0.0

    # Log s measure: int |Im F| d(ln s)
    ln_s = np.log(s_grid)
    tot_log = float(np.trapezoid(abs_im, ln_s))
    neg_log = float(np.trapezoid(neg_im, ln_s))
    w_neg_log = neg_log / tot_log if tot_log > 0 else 0.0

    # Count sign changes above tiny numerical floor
    peak = float(np.max(abs_im))
    thresh = 1e-10 * peak if peak > 0 else 1e-30
    sig = im_vals[np.abs(im_vals) > thresh]
    signs = np.sign(sig)
    sign_changes = int(np.sum(signs[1:] * signs[:-1] < 0)) if len(signs) > 1 else 0

    return {
        "peak_abs": peak,
        "max_pos": float(np.max(pos_im)),
        "max_neg": float(np.max(neg_im)),
        "w_neg_linear": w_neg_lin,
        "w_neg_log_s": w_neg_log,
        "sign_changes": sign_changes,
    }

# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------
def main():
    results = {
        "description": "Wave 30 Track A7: No-Go Test for 4D Lorentz-Invariant Causal-Set Kernels",
        "bd_4layer_verification": {},
        "k_layer_p4": [],
        "smearing_profiles_bare": [],
        "smearing_profiles_dressed_k5": [],
    }

    print("=" * 78)
    print("STEP 1: Verify Standard 4D Benincasa-Dowker Operator (K=4, p=4)")
    print("=" * 78)
    C_bd, alpha_bd, c_bd = solve_K_layer(4, p=4)
    print("Solved C_n (exact vs [1, -9, 16, -8]):")
    for n, val in enumerate(C_bd):
        print(f"  C_{n} = {mp.nstr(val, 25)}")
    print(f"alpha = {mp.nstr(alpha_bd, 25)} (exact 4/sqrt(6) = {mp.nstr(4/mp.sqrt(6), 25)})")
    c2_log = log_coeff_zm(2, C_bd, alpha_bd, c_bd, 4)
    c2_log_ref = -mp.sqrt(6) / (2 * mp.pi)
    print(f"c_{{2,log}} = {mp.nstr(c2_log, 25)} (ref -sqrt(6)/(2pi) = {mp.nstr(c2_log_ref, 25)})")

    # Verify Hankel formula vs direct complex continuation at s = 1.0
    s_test = mp.mpf('1.0')
    im_h = im_F_hankel_exact_mp(s_test, C_bd, alpha_bd, c_bd, 4)
    im_d = im_F_direct_mp(s_test, C_bd, alpha_bd, c_bd, 4, eps=mp.mpf('1e-20'))
    rel_err = abs(im_h - im_d) / abs(im_h)
    print(f"Hankel vs Direct Im F_4(-1 + i0^+):")
    print(f"  Hankel = {mp.nstr(im_h, 20)}")
    print(f"  Direct = {mp.nstr(im_d, 20)}")
    print(f"  RelErr = {mp.nstr(rel_err, 6)}")

    results["bd_4layer_verification"] = {
        "C_n": [float(v) for v in C_bd],
        "alpha": float(alpha_bd),
        "c": float(c_bd),
        "c2_log": float(c2_log),
        "c2_log_ref": float(c2_log_ref),
        "c2_log_rel_err": float(abs(c2_log - c2_log_ref) / abs(c2_log_ref)),
        "hankel_vs_direct_s1_rel_err": float(rel_err),
    }

    print("\n" + "=" * 78)
    print("STEP 2: Generalized K-Layer 4D Benincasa-Dowker Kernels (p=4, K=4..8)")
    print("=" * 78)
    s_grid = np.geomspace(1e-2, 40.0, 220)
    k_rows_csv = []
    im_profiles = {"s": s_grid.tolist()}

    for K in [4, 5, 6, 7, 8]:
        C_k, alpha_k, c_k = solve_K_layer(K, p=4)
        # First uncancelled log term is m* = K - 2
        m_star = K - 2
        c_mstar_log = log_coeff_zm(m_star, C_k, alpha_k, c_k, 4)
        c_mstar_next = log_coeff_zm(m_star + 1, C_k, alpha_k, c_k, 4)
        max_cancel_res = max(
            [abs(mellin_K(mp.mpf(j) / 2, C_k)) for j in range(1, K)]
            + [abs(const_coeff_c0(C_k, alpha_k, c_k, 4)), abs(linear_coeff_c1(C_k, alpha_k, c_k, 4) + 1)]
        )

        # Verify small-s asymptotic Im F_K(-s+i0^+) ~ pi * (-1)^{m*} * c_{m*,log} * s^{m*}
        s_small = mp.mpf('1e-2') if K <= 6 else mp.mpf('5e-2')
        im_small_exact = im_F_hankel_exact_mp(s_small, C_k, alpha_k, c_k, 4)
        im_small_asymp = mp.pi * ((-1)**m_star) * c_mstar_log * (s_small**m_star)
        asymp_ratio = float(im_small_exact / im_small_asymp)

        # Compute Hankel transform over s_grid
        C_flt = np.array([float(v) for v in C_k], dtype=np.float64)
        im_vals = im_F_hankel_scipy(s_grid, C_flt, float(alpha_k), float(c_k), 4.0)
        stats = spectral_stats(s_grid, im_vals)
        im_profiles[f"K{K}"] = im_vals.tolist()

        # Find exact ratio P_{K-1}(K/2) predicted by Pochhammer theorem
        # c_{m*,log} != 0 guaranteed because P_{K-1} has degree K-1 with K-1 distinct roots at 1/2, 1, ..., (K-1)/2
        p_at_next = P_poly(mp.mpf(K) / 2, C_k)

        entry = {
            "K": K,
            "p": 4,
            "alpha": float(alpha_k),
            "C_n": [float(v) for v in C_k],
            "cancelled_logs": [f"c_{{{m},log}}" for m in range(0, m_star)],
            "first_uncancelled_m": m_star,
            "c_mstar_log": float(c_mstar_log),
            "c_mstar_plus_1_log": float(c_mstar_next),
            "P_at_K_over_2": float(p_at_next),
            "max_cancellation_residual": float(max_cancel_res),
            "small_s_test": float(s_small),
            "small_s_exact_over_asymp": asymp_ratio,
            **stats,
        }
        results["k_layer_p4"].append(entry)
        k_rows_csv.append({
            "K": K,
            "alpha": f"{float(alpha_k):.10g}",
            "first_uncancelled_m": m_star,
            "c_mstar_log": f"{float(c_mstar_log):.10e}",
            "P_at_K_over_2": f"{float(p_at_next):.10e}",
            "max_cancel_res": f"{float(max_cancel_res):.3e}",
            "small_s_ratio": f"{asymp_ratio:.6f}",
            "w_neg_linear": f"{stats['w_neg_linear']:.6f}",
            "w_neg_log_s": f"{stats['w_neg_log_s']:.6f}",
            "sign_changes": stats["sign_changes"],
            "peak_abs": f"{stats['peak_abs']:.6e}",
        })

        print(f"\nK = {K} (cancels c_{{-1}}, c_0, c_{{0,log}}..c_{{{m_star-1},log}}; fixes c_1=-1):")
        print(f"  alpha = {mp.nstr(alpha_k, 12)}")
        print(f"  C_n   = {[float(mp.nstr(v, 10)) for v in C_k]}")
        print(f"  max cancel residual = {mp.nstr(max_cancel_res, 4)}")
        print(f"  first uncancelled: m* = {m_star} -> c_{{{m_star},log}} = {mp.nstr(c_mstar_log, 12)} (NONZERO!)")
        print(f"  P_{{K-1}}({K}/2) = {mp.nstr(p_at_next, 12)}")
        print(f"  small-s (s={float(s_small)}) exact/asymp = {asymp_ratio:.6f}")
        print(f"  Im F_K(-s+i0^+) on s in [0.01, 40]: W_-(lin) = {stats['w_neg_linear']*100:.2f}%, "
              f"W_-(log s) = {stats['w_neg_log_s']*100:.2f}%, sign changes = {stats['sign_changes']}, "
              f"peak|Im| = {stats['peak_abs']:.4e}")

    print("\n" + "=" * 78)
    print("STEP 3: Smooth Stretched-Exponential Smearing Profiles f(tau/ell) = exp(-(tau/ell)^p)")
    print("=" * 78)
    # (a) Bare profile K = 1, C_0 = 1, c = 1, alpha = 1
    for p in [2, 4, 6, 8]:
        C_bare = [mp.mpf(1)]
        alpha_bare = mp.mpf(1)
        c_bare = mp.mpf(1)
        c0_log = log_coeff_zm(0, C_bare, alpha_bare, c_bare, p)
        c1_log = log_coeff_zm(1, C_bare, alpha_bare, c_bare, p)
        c2_log = log_coeff_zm(2, C_bare, alpha_bare, c_bare, p)
        s_grid_p = np.geomspace(1e-2, 40.0, 220)
        im_vals = im_F_hankel_scipy(s_grid_p, np.array([1.0]), 1.0, 1.0, float(p))
        stats = spectral_stats(s_grid_p, im_vals)
        # For Gaussian p=2, analytic Hankel transform:
        # int_0^inf tau^2 J_1(sqrt(s)*tau) exp(-tau^2) dtau = (sqrt(s)/4) * exp(-s/4)
        # => Im F(-s+i0^+) = (pi^2 / 2) * exp(-s/4)
        analytic_err = None
        if p == 2:
            im_ana = (math.pi**2 / 2.0) * np.exp(-s_grid_p / 4.0)
            analytic_err = float(np.max(np.abs(im_vals - im_ana) / im_ana))

        entry = {
            "p": p,
            "c0_log": float(c0_log),
            "c1_log": float(c1_log),
            "c2_log": float(c2_log),
            "analytic_max_rel_err": analytic_err,
            **stats,
        }
        results["smearing_profiles_bare"].append(entry)
        extra = f", exact Gaussian rel_err={analytic_err:.2e}" if analytic_err is not None else ""
        print(f"Bare p={p}: c_{{0,log}}={float(c0_log):.6e}, c_{{1,log}}={float(c1_log):.6e}, "
              f"c_{{2,log}}={float(c2_log):.6e} | W_-(lin)={stats['w_neg_linear']*100:.2f}%, "
              f"sign_chg={stats['sign_changes']}{extra}")

    # (b) Dressed K=5 kernel with p in {2, 4, 6, 8} (cancels c_{-1}, c_0, c_{0,log}, c_{1,log}, c_{2,log})
    print("\nDressed K=5 kernels for stretched exponentials p = 2, 4, 6, 8:")
    for p in [2, 4, 6, 8]:
        C_k5, alpha_k5, c_k5 = solve_K_layer(5, p=p)
        c3_log = log_coeff_zm(3, C_k5, alpha_k5, c_k5, p)
        s_grid_p = np.geomspace(1e-2, 40.0, 220)
        im_vals = im_F_hankel_scipy(s_grid_p, np.array([float(v) for v in C_k5]), float(alpha_k5), float(c_k5), float(p))
        stats = spectral_stats(s_grid_p, im_vals)
        entry = {
            "p": p,
            "K": 5,
            "alpha": float(alpha_k5),
            "C_n": [float(v) for v in C_k5],
            "c3_log": float(c3_log),
            **stats,
        }
        results["smearing_profiles_dressed_k5"].append(entry)
        print(f"Dressed K=5, p={p}: alpha={float(alpha_k5):.6g}, c_{{3,log}}={float(c3_log):.6e} (NONZERO!) | "
              f"W_-(lin)={stats['w_neg_linear']*100:.2f}%, W_-(log s)={stats['w_neg_log_s']*100:.2f}%, "
              f"sign_chg={stats['sign_changes']}")

    # Save JSON and CSV outputs
    with open("w30_a7_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("w30_a7_k_layer_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(k_rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(k_rows_csv)
    with open("w30_a7_im_profiles.json", "w") as f:
        json.dump(im_profiles, f)

    print("\nSaved: w30_a7_results.json, w30_a7_k_layer_summary.csv, w30_a7_im_profiles.json")

if __name__ == "__main__":
    main()
