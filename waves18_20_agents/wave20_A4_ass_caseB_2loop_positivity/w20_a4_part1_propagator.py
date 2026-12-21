#!/usr/bin/env python3
"""
Wave 20 Agent 4 - Part 1:
Exact discrete M=6 Aslanbeigi-Saravani-Sorkin (ASS) 4D causal-set propagator:
  G_6(k^2) = 1 / [k^2 * g_6(k^2 * l_0^2)] = -1 / F_6(z),   z = k^2 * l_0^2.

We reconstruct the exact 6-layer (L=6) ASS/Dowker-Glaser 4D coefficients directly
from the exact continuum d'Alembertian moment equations in d=4:
  - Case B (canonical minimal integer-ratio ASS/BDG L=6):
      kills Gamma(n + k/2)/n! for k = 1, 2, 3, 4, 5  and normalizes z^1 coeff to -1.
      Gives exact: a = -2*sqrt(6), b = (40/sqrt(6)) * [1, -20, 85, -146, 112, -32].
  - Case A (alternative L=6 cancelling z^-1, ln z, z ln z, z^2 ln z, z^2; norm z^1=-1)
    is also computed as an exact cross-check.
  - BDG (L=4, standard Benincasa-Dowker-Glaser):
      a = -4/sqrt(6), b = (4/sqrt(6)) * [1, -9, 16, -8] as the baseline benchmark.

Pure local Python (numpy/scipy/mpmath). No network calls.
"""

import numpy as np
from scipy import special
from scipy.ndimage import minimum_filter
import mpmath as mp

C4 = (24.0 / np.pi) ** 0.25


def get_coeffs_bdg():
    b0 = 4.0 / np.sqrt(6.0)
    b = b0 * np.array([1, -9, 16, -8], dtype=np.float64)
    a = -4.0 / np.sqrt(6.0)
    return a, b


def get_coeffs_ass6_case_b():
    """Exact minimal integer-ratio L=6 ASS/BDG operator in d=4."""
    b0 = 40.0 / np.sqrt(6.0)
    b = b0 * np.array([1, -20, 85, -146, 112, -32], dtype=np.float64)
    a = -2.0 * np.sqrt(6.0)
    return a, b


def get_coeffs_ass6_case_a():
    """Alternative L=6 operator cancelling z^-1, ln z, z ln z, z^2 ln z, z^2."""
    mp.mp.dps = 50
    norm_z = 24 * (mp.mpf(1) / 16) * mp.sqrt(24 / mp.pi) * mp.mpf("0.25")
    eqs = [
        (lambda n: mp.gamma(n + mp.mpf("0.5")) / mp.factorial(n), mp.mpf(0)),
        (lambda n: mp.mpf(1), mp.mpf(0)),
        (lambda n: mp.gamma(n + mp.mpf("1.5")) / mp.factorial(n), mp.mpf(0)),
        (lambda n: norm_z * mp.gamma(n + mp.mpf("1.5")) / mp.factorial(n) * mp.digamma(n + mp.mpf("1.5")), mp.mpf(-1)),
        (lambda n: mp.gamma(n + 2) / mp.factorial(n), mp.mpf(0)),
        (lambda n: mp.gamma(n + 2) / mp.factorial(n) * mp.digamma(n + 2), mp.mpf(0)),
    ]
    L = 6
    A = mp.matrix(L, L)
    rhs = mp.matrix(L, 1)
    for i, (fn, r) in enumerate(eqs):
        for n in range(L):
            A[i, n] = fn(n)
        rhs[i] = r
    b = [float(x) for x in mp.lu_solve(A, rhs)]
    a = float(-3 * sum(b[n] * float(mp.digamma(n + 1)) for n in range(L)))
    return a, np.array(b, dtype=np.float64)


def verify_ir_moments_mp(name, b_ratios, a_exact_str, b0_expr):
    """Verify exact moment cancellation at 50 digits using mpmath."""
    mp.mp.dps = 50
    b = [b0_expr * r for r in b_ratios]
    norm_z = 24 * (mp.mpf(1) / 16) * mp.sqrt(24 / mp.pi) * mp.mpf("0.25")
    m = {}
    for k in range(1, 7):
        m[f"k={k}"] = sum(b[n] * mp.gamma(n + mp.mpf(k) / 2) / mp.factorial(n) for n in range(len(b)))
    m["z^1"] = norm_z * sum(
        b[n] * mp.gamma(n + mp.mpf("1.5")) / mp.factorial(n) * mp.digamma(n + mp.mpf("1.5"))
        for n in range(len(b))
    )
    m["z^2"] = sum(
        b[n] * mp.gamma(n + 2) / mp.factorial(n) * mp.digamma(n + 2)
        for n in range(len(b))
    )
    a_calc = -3 * sum(b[n] * mp.digamma(n + 1) for n in range(len(b)))
    print(f"  [50-digit moment check: {name}]")
    print(f"    a_calc   = {mp.nstr(a_calc, 25)}  (expected: {a_exact_str})")
    for k in range(1, 7):
        print(f"    m(k={k})   = {mp.nstr(m[f'k={k}'], 8)}")
    print(f"    m(z^1)   = {mp.nstr(m['z^1'], 25)}")
    print(f"    m(z^2)   = {mp.nstr(m['z^2'], 10)}")


def eval_f_vec(v, b):
    """Evaluate sum_{n=0}^{L-1} b_n (v^n / n!) exp(-v)."""
    res = np.zeros_like(v, dtype=np.float64)
    term = np.ones_like(v, dtype=np.float64)
    for n, bn in enumerate(b):
        if n > 0:
            term = term * v / n
        res += bn * term
    return res * np.exp(-v)


def make_t_grid(n_per_panel=80, panels=(0.0, 0.15, 0.4, 0.8, 1.3, 2.0, 2.8, 3.6, 4.6)):
    """High-accuracy composite Gauss-Legendre grid on t = v^{1/4}."""
    ts, ws = [], []
    xg, wg = np.polynomial.legendre.leggauss(n_per_panel)
    for p0, p1 in zip(panels[:-1], panels[1:]):
        ts.append(0.5 * (p1 - p0) * xg + 0.5 * (p1 + p0))
        ws.append(0.5 * (p1 - p0) * wg)
    t = np.concatenate(ts)
    wt = np.concatenate(ws)
    return t, t ** 4, wt


T_GRID, V_GRID, WT_GRID = make_t_grid()


def make_F_functions(a, b):
    w = 24.0 * 4.0 * T_GRID ** 3 * eval_f_vec(V_GRID, b) * WT_GRID

    def F_complex(z):
        z = complex(z)
        sz = np.sqrt(z)
        x = C4 * sz * T_GRID
        return a + np.dot(w, special.kv(1, x) / x)

    def dF_complex(z):
        z = complex(z)
        sz = np.sqrt(z)
        x = C4 * sz * T_GRID
        return np.dot(w, -special.kv(2, x) / (2.0 * z))

    def F_timelike_arr(s_arr):
        s_arr = np.asarray(s_arr, dtype=np.float64)
        # Chunk to keep memory tiny
        F_re = np.empty_like(s_arr)
        F_im = np.empty_like(s_arr)
        bs = 400
        for i in range(0, len(s_arr), bs):
            sc = s_arr[i : i + bs]
            x = C4 * np.sqrt(sc)[:, None] * T_GRID[None, :]
            F_re[i : i + bs] = a + ((np.pi / (2.0 * x)) * special.y1(x)) @ w
            F_im[i : i + bs] = ((np.pi / (2.0 * x)) * special.j1(x)) @ w
        return F_re, F_im

    def F_eucl_arr(z_arr):
        z_arr = np.asarray(z_arr, dtype=np.float64)
        out = np.empty_like(z_arr)
        bs = 400
        for i in range(0, len(z_arr), bs):
            zc = z_arr[i : i + bs]
            x = C4 * np.sqrt(zc)[:, None] * T_GRID[None, :]
            out[i : i + bs] = a + (special.kv(1, x) / x) @ w
        return out

    return F_complex, dF_complex, F_timelike_arr, F_eucl_arr, w


def winding_number_uhp(w, a, R=500.0, eps=1e-2):
    """Argument principle winding number of F(z) in upper half-plane, |z| <= R."""
    z1 = np.geomspace(eps, R, 350)
    th2 = np.linspace(0.0, np.pi - 2e-4, 450)
    z2 = R * np.exp(1j * th2)
    z3 = -np.geomspace(R, eps, 350) + 1j * 2e-4 * np.geomspace(R, eps, 350)
    th4 = np.linspace(np.pi - 2e-4, 0.0, 120)
    z4 = eps * np.exp(1j * th4)
    z_cont = np.concatenate([z1, z2, z3, z4])

    F_cont = np.empty_like(z_cont)
    bs = 200
    for i in range(0, len(z_cont), bs):
        zc = z_cont[i : i + bs]
        x = C4 * np.sqrt(zc)[:, None] * T_GRID[None, :]
        F_cont[i : i + bs] = a + (special.kv(1, x) / x) @ w
    dphase = np.diff(np.unwrap(np.angle(F_cont)))
    return float(np.sum(dphase) / (2.0 * np.pi))


def find_poles_uhp(F_complex, dF_complex, w, a, rmax=500.0):
    """Find all zeros of F(z) in UHP with |z| <= rmax."""
    # Coarse grid covering |z| <= 200 and outer polar ring up to rmax
    xr = np.linspace(-150, 150, 120)
    yi = np.linspace(0.5, 150, 80)
    X, Y = np.meshgrid(xr, yi)
    Z = (X + 1j * Y).ravel()

    FZ = np.empty_like(Z)
    bs = 400
    for i in range(0, len(Z), bs):
        zc = Z[i : i + bs]
        x = C4 * np.sqrt(zc)[:, None] * T_GRID[None, :]
        FZ[i : i + bs] = a + (special.kv(1, x) / x) @ w

    absF = np.abs(FZ).reshape(X.shape)
    loc_min = (absF == minimum_filter(absF, size=5)) & (absF < 20.0)
    pts = Z.reshape(X.shape)[loc_min]

    poles = []
    for p0 in pts:
        z = complex(p0)
        for _ in range(35):
            fz = F_complex(z)
            dfz = dF_complex(z)
            if abs(dfz) < 1e-20:
                break
            dz = fz / dfz
            z -= dz
            if abs(dz) < 1e-15 * max(1.0, abs(z)):
                break
        if abs(F_complex(z)) < 1e-11 and z.imag > 1e-6 and abs(z) <= rmax:
            if all(abs(z - q[0]) > 1e-4 for q in poles):
                res = -1.0 / dF_complex(z)
                poles.append((z, res))
    poles.sort(key=lambda p: abs(p[0]))
    return poles


def build_spectral_quadrature(F_timelike_arr, poles):
    """Build composite Gauss-Legendre quadrature in log(s) resolving all features."""
    # Breakpoints in s covering IR -> pole projections -> UV
    breaks = [1e-12, 1e-8, 1e-5, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
    for z, _ in poles:
        s0 = -z.real
        if s0 > 1.0:
            breaks.extend([max(1.0, s0 - 15.0), max(1.0, s0 - 5.0), s0, s0 + 5.0, s0 + 15.0])
    breaks.extend([120.0, 180.0, 300.0, 600.0, 1500.0, 5000.0, 2e4])
    breaks = sorted(set(breaks))

    xg, wg = np.polynomial.legendre.leggauss(48)
    s_nodes, ds_weights = [], []
    for s0, s1 in zip(breaks[:-1], breaks[1:]):
        la, lb = np.log(s0), np.log(s1)
        ln_s = 0.5 * (lb - la) * xg + 0.5 * (lb + la)
        w_ln = 0.5 * (lb - la) * wg
        s_seg = np.exp(ln_s)
        s_nodes.append(s_seg)
        ds_weights.append(s_seg * w_ln)
    s_nodes = np.concatenate(s_nodes)
    ds_weights = np.concatenate(ds_weights)

    F_re, F_im = F_timelike_arr(s_nodes)
    rho = -(1.0 / np.pi) * F_im / (F_re ** 2 + F_im ** 2)
    return s_nodes, ds_weights, rho, F_re, F_im


def analyze_operator(name, a, b, save_npz=None):
    print("=" * 78)
    print(f"OPERATOR: {name}")
    print(f"  a = {a:.15f},  -1/a (UV limit of G) = {-1.0/a:.15f}")
    print(f"  b = {np.array2string(b, precision=6, suppress_small=False)}")

    F_c, dF_c, F_tl, F_eucl, w = make_F_functions(a, b)

    # (a) Winding number & exact poles in |z| <= 500
    wn = winding_number_uhp(w, a, R=500.0)
    poles = find_poles_uhp(F_c, dF_c, w, a, rmax=500.0)
    print(f"\n  (a) Winding number (UHP, |z|<=500) = {wn:.6f}  -> {len(poles)} cc pole pairs found:")
    res_sum = 0.0
    for idx, (z, r) in enumerate(poles, 1):
        res_sum += 2.0 * r.real
        print(f"      Pair {idx}: z_{idx}  = {z.real:+.14f} {z.imag:+.14f}i")
        print(f"              |z_{idx}| = {abs(z):.12f},  arg = {np.degrees(np.angle(z)):.6f} deg")
        print(f"              R_{idx}  = {r.real:+.14f} {r.imag:+.14f}i,  2*Re(R_{idx}) = {2*r.real:+.14f}")
        print(f"              |F(z_{idx})| = {abs(F_c(z)):.3e}")

    # (b) High-precision Kallen-Lehmann sum rule
    s_nodes, ds_w, rho, F_re, F_im = build_spectral_quadrature(F_tl, poles)
    I_cut = float(np.dot(ds_w, rho))
    I_pos = float(np.dot(ds_w, np.maximum(rho, 0.0)))
    I_neg = float(np.dot(ds_w, np.minimum(rho, 0.0)))
    I_abs = I_pos - I_neg
    neg_frac_l1 = (-I_neg) / I_abs if I_abs > 0 else 0.0
    kl_residual = 1.0 + res_sum + I_cut
    kl_digits = -np.log10(max(abs(kl_residual), 1e-16))

    print(f"\n  (b) Kallen-Lehmann Sum Rule:")
    print(f"      Z_0 (massless pole)     = +1.000000000000000")
    print(f"      Sum_p 2*Re(R_p) (poles) = {res_sum:+.15f}")
    print(f"      Int rho_cut(s) ds (cut) = {I_cut:+.15f}")
    print(f"      Residual (1+poles+cut)  = {kl_residual:+.3e}  ({kl_digits:.2f} exact digits)")

    print(f"\n  (c) Spectral function rho_cut(s) weights:")
    print(f"      I_pos = {I_pos:+.10f}")
    print(f"      I_neg = {I_neg:+.10f}")
    print(f"      I_abs = {I_abs:+.10f}")
    print(f"      L1 neg fraction |I_neg|/I_abs = {100.0 * neg_frac_l1:.4f}%")
    print(f"      Peak rho_cut = {rho.max():+.6e} at s = {s_nodes[np.argmax(rho)]:.4f}")
    print(f"      Min  rho_cut = {rho.min():+.6e} at s = {s_nodes[np.argmin(rho)]:.4f}")

    # (d) Pointwise spectral reconstruction verification
    print(f"\n  (d) Pointwise G(z) = -1/F(z) vs KL spectral representation:")
    z_test = np.array([0.1, 1.0, 5.0, 10.0, 20.0, 40.0, 100.0, 200.0, 500.0])
    F_test = F_eucl(z_test)
    G_exact = -1.0 / F_test
    for z0, F0, G0 in zip(z_test, F_test, G_exact):
        G_spec = (
            -1.0 / a
            + 1.0 / z0
            + sum(2.0 * (r / (z0 - p)).real for p, r in poles)
            + float(np.dot(ds_w, rho / (z0 + s_nodes)))
        )
        print(
            f"      z={z0:6.1f}: g(z)={-F0/z0:+.10f}, G_exact={G0:+.12f}, "
            f"G_spec={G_spec:+.12f}, diff={G0-G_spec:+.2e}"
        )

    if save_npz is not None:
        pole_z = np.array([p[0] for p in poles], dtype=np.complex128)
        pole_r = np.array([p[1] for p in poles], dtype=np.complex128)
        np.savez(
            save_npz,
            name=name,
            a=a,
            b=b,
            w=w,
            t_grid=T_GRID,
            pole_z=pole_z,
            pole_r=pole_r,
            s_nodes=s_nodes,
            ds_w=ds_w,
            rho=rho,
            kl_residual=kl_residual,
            kl_digits=kl_digits,
            neg_frac_l1=neg_frac_l1,
            I_pos=I_pos,
            I_neg=I_neg,
            I_cut=I_cut,
        )
        print(f"\n  Saved exact representation to {save_npz}")


def main():
    print("WAVE 20 AGENT 4 - PART 1: EXACT M=6 ASS 4D CAUSAL-SET PROPAGATOR")
    print("=" * 78)
    # 50-digit exact moment verification for BDG and ASS M=6 Case B
    verify_ir_moments_mp(
        "BDG (L=4)",
        [1, -9, 16, -8],
        "-4/sqrt(6) = -1.632993161855452065464856",
        mp.mpf(4) / mp.sqrt(6),
    )
    verify_ir_moments_mp(
        "ASS M=6 Case B (canonical)",
        [1, -20, 85, -146, 112, -32],
        "-2*sqrt(6) = -4.898979485566356196394568",
        mp.mpf(40) / mp.sqrt(6),
    )

    a_bdg, b_bdg = get_coeffs_bdg()
    analyze_operator("BDG (L=4 baseline)", a_bdg, b_bdg, save_npz="w20_a4_bdg4_exact.npz")

    a_b, b_b = get_coeffs_ass6_case_b()
    analyze_operator(
        "ASS M=6 Case B (exact integer-ratio, canonical)",
        a_b,
        b_b,
        save_npz="w20_a4_g6_exact.npz",
    )

    a_a, b_a = get_coeffs_ass6_case_a()
    analyze_operator(
        "ASS M=6 Case A (cancels z^2, cross-check)",
        a_a,
        b_a,
        save_npz="w20_a4_g6_caseA_exact.npz",
    )


if __name__ == "__main__":
    main()
