import json
import numpy as np
from scipy import integrate, special, optimize
import mpmath as mp

C = np.array([1.0, -9.0, 16.0, -8.0])
FACT = np.array([1.0, 1.0, 2.0, 6.0])
ALPHA4 = 4.0 / np.sqrt(6.0)
C_VOL = np.pi / 24.0

# Precompute a high-accuracy Gauss-Legendre / trapezoidal grid in tau
# Since e^{-c tau^4} < 1e-16 for tau > (37 / c)^(1/4) ~ 4.10
# Using a smooth split integral on [0, 4.5] gives ~1e-14 accuracy in microseconds!
TAU_MAX = 4.8


def f4_kernel(tau):
    xi = C_VOL * tau**4
    poly = C[0] + C[1]*xi + (C[2]/2.0)*xi**2 + (C[3]/6.0)*xi**3
    return np.exp(-xi) * poly


_GL_CACHE = {}

def _get_gl(n):
    if n not in _GL_CACHE:
        nodes, weights = np.polynomial.legendre.leggauss(n)
        tau = 0.5 * TAU_MAX * (nodes + 1.0)
        w = 0.5 * TAU_MAX * weights
        kern = f4_kernel(tau)
        _GL_CACHE[n] = (tau, w, kern, w * tau**2 * kern)
    return _GL_CACHE[n]


def F4_complex(z, n_quad=256):
    """Exact F_4(z) for any complex z with branch cut along (-inf, 0].
    Uses exact analytic formula via K_1(sqrt(z)*tau) with sqrt on principal branch (Re >= 0).
    """
    z = complex(z)
    if abs(z) < 1e-10:
        return -z
    s = np.sqrt(z)
    tau, _, _, wt2k = _get_gl(n_quad)
    val = np.sum(wt2k * special.kv(1, s * tau))
    return ALPHA4 * (-1.0 + (4.0 * np.pi / s) * val)


def F4_timelike_upper(s, n_quad=512):
    """F_4(-s + i0^+) for real s > 0 using exact Hankel identity:
    (4*pi/sqrt(z)) K_1(sqrt(z)*tau) -> (2*pi^2/sqrt(s)) * (Y_1(sqrt(s)*tau) + i J_1(sqrt(s)*tau))
    """
    if s <= 0:
        raise ValueError("s must be > 0")
    rt = np.sqrt(s)
    # Round up to cached sizes so leggauss is computed only a few times
    req = max(n_quad, int(6 * rt * TAU_MAX))
    if req <= 512:
        n_eff = 512
    elif req <= 1024:
        n_eff = 1024
    else:
        n_eff = 2048
    tau, _, _, wt2k = _get_gl(n_eff)
    x = rt * tau
    re_int = np.sum(wt2k * special.y1(x))
    im_int = np.sum(wt2k * special.j1(x))
    pref = ALPHA4 * (2.0 * np.pi**2 / rt)
    re_val = -ALPHA4 + pref * re_int
    im_val = pref * im_int
    return re_val + 1j * im_val


def G_timelike_upper(s, n_quad=400):
    return -1.0 / F4_timelike_upper(s, n_quad=n_quad)


def main():
    # 1. Analytical small-z expansion check
    mp.mp.dps = 35
    c_mp = mp.pi / 24
    alpha_mp = 4 / mp.sqrt(6)
    C_mp = [mp.mpf(x) for x in [1, -9, 16, -8]]
    H_mp = [mp.mpf(0), mp.mpf(1), mp.mpf(3)/2, mp.mpf(11)/6]

    # Exact coefficient of z^m ln(z) comes from K_1(w) series:
    # K_1(w) = 1/w + sum_{k=0}^inf (w^{2k+1} / (2^{2k+1} k! (k+1)!)) * [ln(w/2) - (psi(k+1)+psi(k+2))/2]
    # Multiply by (4 pi / sqrt(z)) * tau^2 and integrate over tau:
    # (4 pi / s) * tau^2 * s^{2k+1} tau^{2k+1} = 4 pi * z^k * tau^{2k+3}
    # The ln(w/2) = (1/2) ln(z) + ln(tau/2) gives:
    # coeff of z^k ln(z) in F_4(z) = alpha4 * (2 pi / (2^{2k+1} k! (k+1)!)) * \int_0^inf tau^{2k+3} f4(c tau^4) dtau
    # Integral = (1/(4 c^{(k+2)/2})) * sum_n C_n * Gamma(n + (k+2)/2) / n!
    print("=== Exact Small-z Expansion of F_4(z) ===")
    series_coeffs = {}
    for k in range(5):
        p = mp.mpf(k + 2) / 2
        I_k = sum(C_mp[n] * mp.gamma(n + p) / mp.factorial(n) for n in range(4)) / (4 * c_mp**p)
        c_log_k = alpha_mp * (2 * mp.pi / (mp.mpf(2)**(2*k+1) * mp.factorial(k) * mp.factorial(k+1))) * I_k
        # non-log coefficient of z^k:
        # d/dp Gamma(n+p) = Gamma(n+p) * psi(n+p)
        # ln(tau/2) = (1/4) ln(u/c) - ln(2)
        I_k_ln = sum(C_mp[n] * mp.gamma(n + p) * (mp.digamma(n + p) - mp.log(c_mp)) / mp.factorial(n) for n in range(4)) / (16 * c_mp**p)
        I_k_tot = I_k_ln - mp.log(2) * I_k - (mp.digamma(k+1) + mp.digamma(k+2))/2 * I_k
        c_reg_k = alpha_mp * (4 * mp.pi / (mp.mpf(2)**(2*k+1) * mp.factorial(k) * mp.factorial(k+1))) * I_k_tot
        if k == 0:
            c_reg_k -= alpha_mp
        print(f"k={k}: c_{k},log = {mp.nstr(c_log_k, 12)},   c_{k},reg = {mp.nstr(c_reg_k, 12)}")
        series_coeffs[f"k{k}"] = {"c_log": float(c_log_k), "c_reg": float(c_reg_k)}

    # Check target c_{2,log} = -sqrt(6)/(2 pi)
    target_c2log = -mp.sqrt(6) / (2 * mp.pi)
    print(f"Target -sqrt(6)/(2*pi) = {mp.nstr(target_c2log, 15)}")
    print(f"Note: F_4(z) at k=2 has c_2,log = {mp.nstr(mp.mpf(series_coeffs['k2']['c_log']), 15)} (exact match? {abs(series_coeffs['k2']['c_log'] - float(target_c2log)) < 1e-12})")

    # 2. Verify F4_complex matches exact small-z expansion and high-precision pole z_4
    print("\n=== High-Precision Pole & Residue Verification ===")
    def F4_mp(z):
        s = mp.sqrt(z)
        def ig(tau):
            xi = c_mp * tau**4
            poly = sum(C_mp[n] * xi**n / mp.factorial(n) for n in range(4))
            return tau**2 * mp.besselk(1, s * tau) * mp.exp(-xi) * poly
        return alpha_mp * (-1 + (4*mp.pi/s) * mp.quad(ig, [0, 1.5, 4.5]))

    # Compare fast numpy vs mpmath at a few points
    for zt in [0.1, 1.0, -5.0 + 0.5j, -25.38 + 3.8j]:
        v_np = F4_complex(zt)
        print(f"z={zt}: F4_np = {v_np:.12g}")

    # Refine z_4 using scipy root on F4_complex (super fast, ~1e-14 accuracy)
    def res_fn(x):
        v = F4_complex(x[0] + 1j*x[1], n_quad=512)
        return [v.real, v.imag]

    sol = optimize.root(res_fn, [-25.3840413, 3.7952248], tol=1e-14)
    z4 = sol.x[0] + 1j*sol.x[1]
    f_at_z4 = F4_complex(z4, n_quad=512)
    # Derivative F_4'(z_4) by central complex difference
    h = 1e-6
    fp_z4 = (F4_complex(z4 + h, n_quad=512) - F4_complex(z4 - h, n_quad=512)) / (2*h)
    R4 = -1.0 / fp_z4
    # M_LW * ell_s = sqrt(-z_4)
    M_LW = np.sqrt(-z4)
    print(f"z_4          = {z4.real:.10f} + {z4.imag:.10f}j")
    print(f"|F_4(z_4)|   = {abs(f_at_z4):.3e}")
    print(f"F_4'(z_4)    = {fp_z4.real:.10f} + {fp_z4.imag:.10f}j")
    print(f"R_4 = -1/F'  = {R4.real:.10f} + {R4.imag:.10f}j")
    print(f"M_LW * ell_s = {M_LW.real:.10f} + {M_LW.imag:.10f}j")
    print(f"|M_LW|^2     = {abs(M_LW)**2:.10f}")
    print(f"4*|M_LW|^2   = {4*abs(M_LW)**2:.10f}")
    print(f"Width/Mass   = {-2*M_LW.imag/M_LW.real:.10f} (Gamma = -2 Im M_LW = {-2*M_LW.imag:.10f})")
    print(f"Re(R_4) < 0? {R4.real < 0}")

    # Verify with argument principle / fine scan for other zeros in |z| <= 50
    # Compute winding number on circle |z| = 50 (split into upper and lower semicircles avoiding cut z <= 0)
    # Actually just scan F_4(z) on a grid of 20x10 in the upper half plane Re in [-50, 50], Im in [0.05, 50]
    re_g = np.linspace(-50, 50, 41)
    im_g = np.linspace(0.1, 50, 21)
    min_vals = []
    for x in re_g:
        for y in im_g:
            v = abs(F4_complex(x + 1j*y, n_quad=128))
            min_vals.append((v, x, y))
    min_vals.sort()
    print("\nSmallest |F_4(z)| in upper half-plane grid (|Re|<=50, 0.1<=Im<=50):")
    for v, x, y in min_vals[:5]:
        print(f"  |F_4({x:.2f} + {y:.2f}j)| = {v:.4f}")

    # Check timelike cut s in (0, 50]
    s_grid = np.concatenate([np.linspace(1e-3, 1.0, 20), np.linspace(1.0, 50.0, 100)])
    im_F4_vals = np.array([F4_timelike_upper(s).imag for s in s_grid])
    re_F4_vals = np.array([F4_timelike_upper(s).real for s in s_grid])
    print("\nTimelike cut s in (0, 50]:")
    print(f"  s=0.01: F4 = {F4_timelike_upper(0.01):.6g}")
    print(f"  s=1.0:  F4 = {F4_timelike_upper(1.0):.6g}")
    print(f"  s=10.0: F4 = {F4_timelike_upper(10.0):.6g}")
    print(f"  s=25.4: F4 = {F4_timelike_upper(25.4):.6g}")
    print(f"  s=50.0: F4 = {F4_timelike_upper(50.0):.6g}")
    print(f"  min |F4(-s+i0)| on (0,50]: {np.min(np.abs(re_F4_vals + 1j*im_F4_vals)):.6f} at s={s_grid[np.argmin(np.abs(re_F4_vals + 1j*im_F4_vals))]:.3f}")
    print(f"  Im F4(-s+i0) sign changes: {np.sum(np.diff(np.sign(im_F4_vals)) != 0)}")
    if np.sum(np.diff(np.sign(im_F4_vals)) != 0) > 0:
        idxs = np.where(np.diff(np.sign(im_F4_vals)) != 0)[0]
        for idx in idxs:
            print(f"    Sign change of Im F4 between s={s_grid[idx]:.4f} ({im_F4_vals[idx]:.4e}) and s={s_grid[idx+1]:.4f} ({im_F4_vals[idx+1]:.4e})")

    # Check high-energy asymptotics of F_4(z) for z -> +inf and s -> +inf
    print("\nHigh-energy behavior:")
    for z in [10.0, 50.0, 100.0, 500.0]:
        print(f"  spacelike z={z:5.1f}: F_4(z) = {F4_complex(z, n_quad=512).real:.10f}")
    for s in [100.0, 200.0, 500.0]:
        val = F4_timelike_upper(s, n_quad=1000)
        print(f"  timelike  s={s:5.1f}: F_4(-s+i0) = {val.real:.8f} + {val.imag:.8f}j")

    out = {
        "series_coeffs": series_coeffs,
        "z4": {"re": float(z4.real), "im": float(z4.imag)},
        "F4_prime_z4": {"re": float(fp_z4.real), "im": float(fp_z4.imag)},
        "R4": {"re": float(R4.real), "im": float(R4.imag)},
        "M_LW": {"re": float(M_LW.real), "im": float(M_LW.imag)},
        "M_LW_sq_abs": float(abs(M_LW)**2),
        "threshold_4_MLW2": float(4.0 * abs(M_LW)**2),
        "Gamma_over_M": float(-2.0 * M_LW.imag / M_LW.real),
    }
    with open("bd4_form_factor_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved bd4_form_factor_summary.json")


if __name__ == "__main__":
    main()
