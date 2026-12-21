#!/usr/bin/env python3
"""
Wave 20 Agent 4 - Part 2:
Exact 4D Gegenbauer 3D non-factorizable 2-loop sunrise integral using the TRUE
discrete M=6 ASS propagator G_6(z) = 1 / [z * g_6(z)] (NOT a surrogate!).

Computes across Lambda^2 in {1, 5, 10, 20, 40, 100, 200}:
  1. I_sun^(6)(Lambda^2) and I_sun^EH(Lambda^2) = 2 * Lambda^2 / (16*pi^2)^2
  2. Ratio I_sun^(6)(Lambda^2) / I_sun^EH(Lambda^2)
  3. 1-loop tadpole P_1^(6)(Lambda^2) = (1/(16*pi^2)) int_0^{Lambda^2} dx x G_6(x)
  4. Factorized comparison: [P_1^(6)]^2 / [Lambda^2 * I_sun^(6)] vs EH (= 0.5)
     and direct suppression ratio [P_1^(6)]^2 / I_sun^(6)
  5. Cross-check against BDG (L=4) and ASS M=6 Case A (z^2-cancelled) exact propagators.

Pure local Python (numpy/scipy). No network calls.
"""

import numpy as np
from scipy import special, interpolate

C4 = (24.0 / np.pi) ** 0.25


def build_true_G_interpolator(npz_path, z_max=900.0):
    """Build exact spline for z * G(z) = -z / F(z) = 1 / g(z) (smooth at z=0, equals 1 at z=0!)."""
    d = np.load(npz_path)
    a = float(d["a"])
    w = d["w"]
    t_g = d["t_grid"]

    # Dense grid in z with fine resolution near 0 and smooth spacing to z_max
    z_grid = np.concatenate([
        np.array([0.0]),
        np.geomspace(1e-5, 1.0, 200),
        np.geomspace(1.0, z_max, 500)[1:],
    ])
    inv_g = np.empty_like(z_grid)
    inv_g[0] = 1.0  # exact IR limit: g(0) = 1 -> 1/g(0) = 1

    z_pos = z_grid[1:]
    bs = 200
    for i in range(0, len(z_pos), bs):
        zc = z_pos[i : i + bs]
        x = C4 * np.sqrt(zc)[:, None] * t_g[None, :]
        F = a + (special.kv(1, x) / x) @ w
        inv_g[i + 1 : i + 1 + len(zc)] = -zc / F

    # Smoothness check: use CubicSpline in z? Better: u = sqrt(z) for ultra-accuracy near z=0!
    u_grid = np.sqrt(z_grid)
    spline = interpolate.CubicSpline(u_grid, inv_g)

    def G_eval(z):
        z_arr = np.asarray(z, dtype=np.float64)
        inv_g_val = spline(np.sqrt(np.maximum(z_arr, 0.0)))
        return inv_g_val / np.maximum(z_arr, 1e-300)

    def inv_g_eval(z):
        z_arr = np.asarray(z, dtype=np.float64)
        return spline(np.sqrt(np.maximum(z_arr, 0.0)))

    return G_eval, inv_g_eval, float(-1.0 / a), str(d["name"])


def compute_sunrise_and_p1(G_eval, inv_g_eval, lam2, n_rad=48, n_ang=48):
    """
    Compute exact 3D 4D-Gegenbauer 2-loop sunrise integral:
      I_sun(Lambda^2) = (1/(16*pi^2)^2) int_0^{lam2} dx int_0^{lam2} dy
                         * [1/g(x)] * [1/g(y)] * <G(x + y + 2*sqrt(x*y)*cos(theta))>_{S^3}
    Using exact symmetry x <-> y:
      int_0^{lam2} dx int_0^{lam2} dy = 2 int_0^{lam2} dx int_0^x dy
    and changing variables y = r * x with r in [0, 1] (dy = x dr):
      I_sun = (2/(16*pi^2)^2) int_0^{lam2} dx int_0^1 dr
               * [1/g(x)] * [1/g(r*x)] * < 1 / [(1 + r + 2*sqrt(r)*cos(theta)) * g(x*(1+r+2*sqrt(r)*cos(theta)))] >_{S^3}
    Notice the exact cancellation of the 1/x factor!
    For EH (g=1): < 1/(1 + r + 2*sqrt(r)*cos(theta)) >_{S^3} = 1 for all r in [0, 1)!
    So I_sun^EH = (2/(16*pi^2)^2) * lam2 * 1 = 2 * lam2 / (16*pi^2)^2 EXACTLY!
    """
    # Composite Gauss-Legendre in x on [0, lam2]
    xg, wg = np.polynomial.legendre.leggauss(n_rad)
    x = 0.5 * lam2 * (xg + 1.0)
    wx = 0.5 * lam2 * wg

    # Gauss-Legendre in r on [0, 1] (clustered slightly near r=1 using r = 1 - u^2 so x~y singularity is ultra-resolved!)
    ug, wu = np.polynomial.legendre.leggauss(n_rad)
    u = 0.5 * (ug + 1.0)
    du = 0.5 * wu
    r = 1.0 - u ** 2
    wr = 2.0 * u * du  # dr = 2 u du (absolute value)

    # Exact Gauss-Chebyshev type-2 angular quadrature on S^3:
    # (2/pi) int_0^pi sin^2(theta) f(cos theta) dtheta ~= (2/(n_ang+1)) sum sin^2(theta_j) f(cos theta_j)
    j = np.arange(1, n_ang + 1, dtype=np.float64)
    theta = j * np.pi / (n_ang + 1.0)
    cos_th = np.cos(theta)
    w_th = (2.0 / (n_ang + 1.0)) * np.sin(theta) ** 2

    # 1-loop tadpole P_1(lam2) = (1/(16*pi^2)) int_0^{lam2} dx [1/g(x)]
    inv_g_x = inv_g_eval(x)
    pref1 = 1.0 / (16.0 * np.pi ** 2)
    P1 = pref1 * float(np.dot(wx, inv_g_x))
    P1_eh = pref1 * lam2

    # 1-loop-like normalized scalar integral J_1 = int_0^{lam2} dx x G(x)^2 / (16*pi^2) (Wait: IR-log divergent for massless, compute from x=1)
    # 2-loop sunrise: loop over x slices to stay fast & low-memory
    sqrt_r = np.sqrt(r)  # (R,)
    # denom[r, th] = 1 + r + 2 sqrt(r) cos(th)
    denom = 1.0 + r[:, None] + 2.0 * sqrt_r[:, None] * cos_th[None, :]  # (R, A)
    w_ang_over_denom = w_th[None, :] / denom  # (R, A)

    total = 0.0
    for ix, (xi, wxi, igx) in enumerate(zip(x, wx, inv_g_x)):
        igy = inv_g_eval(r * xi)  # (R,)
        z_kq = xi * denom  # (R, A)
        ig_kq = inv_g_eval(z_kq)  # (R, A)
        ang_avg = ig_kq @ w_th  # WAIT: we need (1/denom) * ig_kq !
        ang_avg = np.sum(w_ang_over_denom * ig_kq, axis=1)  # (R,)
        total += wxi * igx * float(np.dot(wr * igy, ang_avg))

    pref2 = 2.0 / (16.0 * np.pi ** 2) ** 2
    I_sun = pref2 * total
    I_sun_eh = pref2 * lam2  # exact analytic!
    return I_sun, I_sun_eh, P1, P1_eh


def run_benchmark(npz_path, lam2_list):
    G_eval, inv_g_eval, uv_G, name = build_true_G_interpolator(npz_path, z_max=900.0)
    print("=" * 98)
    print(f"2-LOOP 4D GEGENBAUER SUNRISE INTEGRAL: {name}")
    print(f"  Exact UV plateau G(z -> inf) = -1/a = {uv_G:.12f}")
    print(
        f"{'Lam2':>6s} | {'I_sun^(6)':>12s} | {'I_sun^EH':>12s} | {'I6/I_EH':>10s} | "
        f"{'P1^(6)':>11s} | {'P1^2/I_sun':>12s} | {'(P1^2)/(Lam2*I)':>15s} | {'Ratio vs EH(0.5)':>16s}"
    )
    print("-" * 98)
    rows = []
    for lam2 in lam2_list:
        I_sun, I_eh, P1, P1_eh = compute_sunrise_and_p1(G_eval, inv_g_eval, float(lam2), n_rad=48, n_ang=48)
        r_eh = I_sun / I_eh
        p1_sq_over_i = (P1 ** 2) / I_sun
        dimless = (P1 ** 2) / (lam2 * I_sun)
        vs_eh = dimless / 0.5
        print(
            f"{lam2:6.0f} | {I_sun:12.5e} | {I_eh:12.5e} | {r_eh:10.5f} | "
            f"{P1:11.4e} | {p1_sq_over_i:12.4f} | {dimless:15.6f} | {vs_eh:15.3f}x"
        )
        rows.append((lam2, I_sun, I_eh, r_eh, P1, p1_sq_over_i, dimless, vs_eh))
    return rows


def verify_eh_exact():
    """Verify our 3D quadrature reproduces the exact analytic EH sunrise = 2*lam2/(16*pi^2)^2."""
    G_eh = lambda z: 1.0 / np.maximum(z, 1e-300)
    ig_eh = lambda z: np.ones_like(np.asarray(z, dtype=np.float64))
    I_sun, I_eh, P1, P1_eh = compute_sunrise_and_p1(G_eh, ig_eh, 40.0, n_rad=48, n_ang=48)
    rel_err = abs(I_sun - I_eh) / I_eh
    print(f"[EH analytic check at Lambda^2=40] I_sun={I_sun:.12e}, exact={I_eh:.12e}, rel_err={rel_err:.3e}")
    # Also check angular-factorized vs exact for EH:
    print(f"  P1={P1:.10e}, exact={P1_eh:.10e}, P1^2/(lam2*I_sun)={P1**2/(40.0*I_sun):.10f} (exact=0.5)")


def check_quadrature_convergence(npz_path):
    """Verify (n_rad, n_ang) convergence for Lambda^2 = 40 and 200."""
    G_eval, inv_g_eval, _, _ = build_true_G_interpolator(npz_path, z_max=900.0)
    print("\n[Quadrature convergence check for TRUE ASS M=6 Case B]")
    for lam2 in [40.0, 200.0]:
        I32, _, _, _ = compute_sunrise_and_p1(G_eval, inv_g_eval, lam2, n_rad=32, n_ang=32)
        I48, _, _, _ = compute_sunrise_and_p1(G_eval, inv_g_eval, lam2, n_rad=48, n_ang=48)
        I64, _, _, _ = compute_sunrise_and_p1(G_eval, inv_g_eval, lam2, n_rad=64, n_ang=64)
        print(
            f"  Lambda^2={lam2:5.0f}: I(32)={I32:.10e}, I(48)={I48:.10e}, I(64)={I64:.10e}, "
            f"|I48-I64|/I64={abs(I48-I64)/I64:.3e}"
        )


def main():
    print("WAVE 20 AGENT 4 - PART 2: EXACT 4D GEGENBAUER 2-LOOP SUNRISE INTEGRAL")
    verify_eh_exact()
    lam2_list = [1, 5, 10, 20, 40, 100, 200]

    rows_b = run_benchmark("w20_a4_g6_exact.npz", lam2_list)
    rows_a = run_benchmark("w20_a4_g6_caseA_exact.npz", lam2_list)
    rows_bdg = run_benchmark("w20_a4_bdg4_exact.npz", lam2_list)

    check_quadrature_convergence("w20_a4_g6_exact.npz")

    # Save exact table for reference
    np.savez(
        "w20_a4_sunrise_results.npz",
        lam2=np.array(lam2_list, dtype=np.float64),
        rows_b=np.array(rows_b, dtype=np.float64),
        rows_a=np.array(rows_a, dtype=np.float64),
        rows_bdg=np.array(rows_bdg, dtype=np.float64),
    )
    print("\nSaved results to w20_a4_sunrise_results.npz")


if __name__ == "__main__":
    main()
